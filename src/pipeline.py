"""Orquestra: baixa ISP -> resume por delegacia -> gera fichas -> classifica -> indexa RAG.

`carregar()` é idempotente e usa cache em disco; o painel chama periodicamente
para pegar atualizações do ISP sem reiniciar.
"""
from __future__ import annotations

import pickle
import threading
from dataclasses import dataclass, field
from datetime import datetime

import pandas as pd

import config
from src import isp_loader
from src.classifier import classificar
from src.synthetic import gerar_fichas

VERSAO = 3  # incremente ao mudar a lógica de geração/classificação
CACHE = config.PROC_DIR / f"estado_v{VERSAO}.pkl"
_lock = threading.Lock()


@dataclass
class Estado:
    isp: pd.DataFrame
    resumo: pd.DataFrame
    fichas: pd.DataFrame
    periodo: str
    atualizado_em: datetime
    fonte_mtime: float
    extras: dict = field(default_factory=dict)


_estado: Estado | None = None


def _construir() -> Estado:
    isp = isp_loader.carregar_isp()
    resumo = isp_loader.resumo_por_delegacia(isp)
    fichas = classificar(gerar_fichas(resumo, isp))
    return Estado(isp, resumo, fichas, isp_loader.periodo_txt(isp), datetime.now(),
                  isp_loader.ISP_FILE.stat().st_mtime)


def carregar(forcar_download: bool = False) -> Estado:
    """Retorna o estado atual; reconstrói se o arquivo do ISP mudou."""
    global _estado
    with _lock:
        try:
            isp_loader.baixar_isp(force=forcar_download)
        except Exception as e:  # sem internet: segue com o cache local (ou com a cópia versionada)
            print(f"[aviso] não foi possível atualizar o ISP: {e}")
            if not isp_loader.ISP_FILE.exists():
                import gzip
                import shutil
                with gzip.open(isp_loader.SNAPSHOT, "rb") as a, isp_loader.ISP_FILE.open("wb") as b:
                    shutil.copyfileobj(a, b)
        mtime = isp_loader.ISP_FILE.stat().st_mtime
        if _estado and _estado.fonte_mtime == mtime:
            return _estado
        if CACHE.exists():
            with CACHE.open("rb") as f:
                cached: Estado = pickle.load(f)
            if cached.fonte_mtime == mtime:
                _estado = cached
                return _estado
        _estado = _construir()
        with CACHE.open("wb") as f:
            pickle.dump(_estado, f)
        return _estado


def filtrar(fichas: pd.DataFrame, zonas=None, bairros=None, faixas=None, crimes=None) -> pd.DataFrame:
    m = pd.Series(True, index=fichas.index)
    if zonas:
        m &= fichas["zona"].isin(zonas)
    if bairros:
        m &= fichas["bairro"].isin(bairros)
    if faixas:
        m &= fichas["faixa_etaria"].isin(faixas)
    if crimes:
        m &= fichas["crime"].isin(crimes)
    return fichas[m]
