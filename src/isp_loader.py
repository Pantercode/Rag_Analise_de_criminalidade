"""Carga dos dados REAIS do ISP-RJ (Instituto de Segurança Pública do Rio de Janeiro).

Por que o RJ: o ISP publica a base aberta mais granular do país — registros mensais
por delegacia (CISP) desde 2003, com ~60 indicadores, incluindo presos em flagrante
(apf) e adolescentes apreendidos (aaapai). Nenhum outro estado oferece algo
equivalente em nível de delegacia com essa série histórica.

A base é agregada (não tem nomes). A ficha individual é gerada em `synthetic.py`
calibrada por estes números.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import requests

import config

ISP_FILE = config.RAW_DIR / "BaseDPEvolucaoMensalCisp.csv"

# Grupos de crime usados em todo o projeto: rótulo -> coluna do ISP
CRIMES = {
    "Roubo": "total_roubos",
    "Furto": "total_furtos",
    "Tráfico de drogas": "trafico_drogas",
    "Posse de drogas": "posse_drogas",
    "Homicídio (CVLI)": "cvli",
    "Lesão corporal": "lesao_corp_dolosa",
    "Estelionato": "estelionato",
    "Ameaça": "ameaca",
    "Estupro": "estupro",
}
ROUBO_DETALHE = {
    "Roubo a transeunte": "roubo_transeunte",
    "Roubo de celular": "roubo_celular",
    "Roubo em coletivo": "roubo_em_coletivo",
    "Roubo de veículo": "roubo_veiculo",
    "Roubo de carga": "roubo_carga",
    "Roubo a comércio": "roubo_comercio",
}

# Área de abrangência das delegacias da capital. Bairro principal, zona e
# comunidades de referência. Referência aproximada — validar com o mapa de
# circunscrições do ISP antes de uso oficial.
DELEGACIAS: dict[int, tuple[str, str, str]] = {
    1: ("Centro / Saúde / Gamboa", "Centro", "Morro da Providência"),
    4: ("Centro (Central do Brasil)", "Centro", ""),
    5: ("Lapa / Centro", "Centro", ""),
    6: ("Cidade Nova / Estácio / Rio Comprido", "Centro", "São Carlos, Turano"),
    7: ("Santa Teresa", "Centro", "Prazeres, Fallet-Fogueteiro"),
    9: ("Catete / Flamengo / Laranjeiras", "Zona Sul", "Santo Amaro, Tavares Bastos"),
    10: ("Botafogo / Urca", "Zona Sul", "Santa Marta"),
    11: ("Rocinha", "Zona Sul", "Rocinha"),
    12: ("Copacabana", "Zona Sul", "Babilônia, Chapéu Mangueira, Tabajaras"),
    13: ("Ipanema", "Zona Sul", "Cantagalo, Pavão-Pavãozinho"),
    14: ("Leblon", "Zona Sul", "Vidigal, Cruzada São Sebastião"),
    15: ("Gávea / Jardim Botânico / São Conrado", "Zona Sul", "Parque da Cidade"),
    16: ("Barra da Tijuca / Itanhangá", "Zona Oeste", "Rio das Pedras, Muzema"),
    17: ("São Cristóvão", "Zona Norte", "Barreira do Vasco, Tuiuti"),
    18: ("Praça da Bandeira / Maracanã", "Zona Norte", "Mangueira"),
    19: ("Tijuca", "Zona Norte", "Borel, Formiga, Salgueiro"),
    20: ("Vila Isabel / Grajaú / Andaraí", "Zona Norte", "Macacos, Andaraí"),
    21: ("Bonsucesso / Ramos", "Zona Norte", "Complexo da Maré"),
    22: ("Penha / Olaria", "Zona Norte", "Vila Cruzeiro, Complexo da Penha"),
    23: ("Méier", "Zona Norte", ""),
    24: ("Piedade / Quintino", "Zona Norte", ""),
    25: ("Engenho Novo", "Zona Norte", "Jacarezinho"),
    26: ("Todos os Santos / Lins", "Zona Norte", "Complexo do Lins"),
    27: ("Vicente de Carvalho / Irajá", "Zona Norte", "Juramento"),
    28: ("Campinho / Praça Seca", "Zona Norte", "Bateau Mouche, Chacrinha"),
    29: ("Madureira / Oswaldo Cruz", "Zona Norte", "Serrinha"),
    30: ("Marechal Hermes / Deodoro", "Zona Norte", ""),
    31: ("Ricardo de Albuquerque / Anchieta", "Zona Norte", ""),
    32: ("Taquara / Jacarepaguá", "Zona Oeste", "Cidade de Deus"),
    33: ("Realengo / Padre Miguel", "Zona Oeste", "Vila Vintém"),
    34: ("Bangu", "Zona Oeste", "Vila Kennedy"),
    35: ("Campo Grande", "Zona Oeste", ""),
    36: ("Santa Cruz", "Zona Oeste", "Antares"),
    37: ("Ilha do Governador", "Zona Norte", "Dendê"),
    38: ("Brás de Pina / Cordovil", "Zona Norte", "Cidade Alta"),
    39: ("Pavuna / Costa Barros", "Zona Norte", "Chapadão, Pedreira"),
    40: ("Honório Gurgel / Rocha Miranda", "Zona Norte", ""),
    41: ("Tanque / Freguesia", "Zona Oeste", ""),
    42: ("Recreio / Vargens", "Zona Oeste", ""),
    43: ("Guaratiba / Sepetiba", "Zona Oeste", ""),
    44: ("Inhaúma / Engenho da Rainha", "Zona Norte", ""),
    45: ("Complexo do Alemão", "Zona Norte", "Complexo do Alemão"),
}


def baixar_isp(force: bool = False) -> bool:
    """Baixa a base do ISP se não existir ou estiver velha. Retorna True se atualizou."""
    idade_h = (time.time() - ISP_FILE.stat().st_mtime) / 3600 if ISP_FILE.exists() else 1e9
    if not force and idade_h < config.ISP_REFRESH_HOURS:
        return False
    r = requests.get(config.ISP_URL, timeout=120)
    r.raise_for_status()
    ISP_FILE.write_bytes(r.content)
    return True


SNAPSHOT = config.DATA_DIR / "isp_snapshot.csv.gz"  # cópia versionada, usada se o site do ISP estiver fora


def carregar_isp() -> pd.DataFrame:
    """Base mensal da capital do RJ, com bairro/zona/comunidades e data."""
    if not ISP_FILE.exists():
        try:
            baixar_isp(force=True)
        except Exception as e:
            import gzip
            import shutil
            print(f"[aviso] ISP indisponível ({e}); usando a cópia local {SNAPSHOT.name}")
            with gzip.open(SNAPSHOT, "rb") as a, ISP_FILE.open("wb") as b:
                shutil.copyfileobj(a, b)
    df = pd.read_csv(ISP_FILE, sep=";", encoding="latin1", low_memory=False)
    df = df[df["munic"] == "Rio de Janeiro"].copy()
    df = df[df["cisp"].isin(DELEGACIAS)]
    df["data"] = pd.to_datetime(dict(year=df["ano"], month=df["mes"], day=1))
    df["bairro"] = df["cisp"].map(lambda c: DELEGACIAS[c][0])
    df["zona"] = df["cisp"].map(lambda c: DELEGACIAS[c][1])
    df["comunidades"] = df["cisp"].map(lambda c: DELEGACIAS[c][2])
    num = list(CRIMES.values()) + list(ROUBO_DETALHE.values()) + ["apf", "aaapai", "cmp", "cmba"]
    for c in num:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
    return df


def janela(df: pd.DataFrame, meses: int = config.JANELA_MESES, deslocamento: int = 0) -> pd.DataFrame:
    """Recorta os últimos `meses` meses (deslocamento=meses -> período anterior)."""
    fim = df["data"].max() - pd.DateOffset(months=deslocamento)
    ini = fim - pd.DateOffset(months=meses - 1)
    return df[(df["data"] >= ini) & (df["data"] <= fim)]


def resumo_por_delegacia(df: pd.DataFrame) -> pd.DataFrame:
    """Agregado dos últimos 12 meses por delegacia + variação vs. 12 meses anteriores."""
    atual = janela(df)
    anterior = janela(df, deslocamento=config.JANELA_MESES)
    cols = list(CRIMES.values()) + list(ROUBO_DETALHE.values()) + ["apf", "aaapai", "cmp", "cmba"]
    keys = ["cisp", "bairro", "zona", "comunidades"]
    a = atual.groupby(keys, as_index=False)[cols].sum()
    p = anterior.groupby("cisp")[list(CRIMES.values())].sum().add_suffix("_ant")
    a = a.merge(p, left_on="cisp", right_index=True, how="left")
    a = a.rename(columns={v: k for k, v in CRIMES.items()})
    a = a.rename(columns={v: k for k, v in ROUBO_DETALHE.items()})
    total_pres = a["apf"] + a["aaapai"] + a["cmp"] + a["cmba"]
    a["pct_adolescentes"] = ((a["aaapai"] + a["cmba"]) / total_pres.replace(0, np.nan)).fillna(0).astype(float)
    a["total_ocorrencias"] = a[list(CRIMES)].sum(axis=1)

    # Quociente locacional: quanto um crime está SOBRE-representado no bairro em
    # relação à cidade (>1 = acima da média). Isso revela o crime "característico"
    # do lugar, e não só o mais volumoso (que quase sempre é roubo/furto).
    # Suavização bayesiana (k=300 ocorrências "virtuais" na média da cidade) e mínimo
    # de 20 casos evitam que delegacias pequenas gerem QL alto por acaso.
    share_cidade = a[list(CRIMES)].sum() / a[list(CRIMES)].sum().sum()
    k = 300
    for c in CRIMES:
        share_local = (a[c] + k * share_cidade[c]) / (a["total_ocorrencias"] + k)
        a[f"QL_{c}"] = (share_local / share_cidade[c]).where(a[c] >= 20, np.nan)
        ant = a[f"{CRIMES[c]}_ant"].replace(0, np.nan)
        a[f"var_{c}"] = ((a[c] - ant) / ant).astype(float)
    ql_cols = [f"QL_{c}" for c in CRIMES]
    a["crime_mais_volumoso"] = a[list(CRIMES)].idxmax(axis=1)
    a["crime_caracteristico"] = a[ql_cols].astype(float).idxmax(axis=1).str.replace("QL_", "", regex=False)
    a["ql_caracteristico"] = a[ql_cols].astype(float).max(axis=1)
    return a.sort_values("total_ocorrencias", ascending=False).reset_index(drop=True)


def periodo_txt(df: pd.DataFrame) -> str:
    at = janela(df)
    return f"{at['data'].min():%m/%Y} a {at['data'].max():%m/%Y}"
