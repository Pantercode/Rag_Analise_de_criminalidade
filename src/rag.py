"""RAG híbrido local (sem custo de embeddings, roda offline).

Pipeline de recuperação:
  1. Entendimento da consulta: detecta bairros, comunidades, crimes, faixas etárias e
     zonas citados (com tolerância a acento/caixa) e os transforma em filtros/boosts.
  2. Três recuperadores em paralelo:
       * lexical por palavras (TF-IDF uni+bigramas, sublinear — comportamento tipo BM25);
       * lexical por n-gramas de caracteres (robusto a erro de digitação: "trafco", "mare");
       * semântico latente (LSA: SVD sobre TF-IDF) — aproxima sinônimos e contexto
         ("assalto" ~ "roubo", "jovens" ~ "adolescente").
  3. Fusão por Reciprocal Rank Fusion (RRF) + boost de entidades.
  4. Diversificação por MMR (Maximal Marginal Relevance) — evita 8 fichas idênticas.
  5. Cada resultado volta com tipo, score, e de quais recuperadores veio (para a UI
     mostrar a "trilha de evidências").

Documentos: fichas individuais, resumos REAIS por delegacia (ISP-RJ), catálogo de
programas, nota metodológica e "cartões de insight" agregados (faixa x crime, zona x crime).
"""
from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
from sklearn.preprocessing import normalize

from src.charts import br
from src.classifier import PROGRAMAS
from src.isp_loader import CRIMES

METODOLOGIA = (
    "Nota metodológica: os números por bairro/delegacia são REAIS, do Instituto de Segurança Pública do RJ "
    "(ISP-RJ, base BaseDPEvolucaoMensalCisp, últimos 12 meses). As fichas individuais (nome, idade, local da "
    "prisão, passagens, descritivo) são FICTÍCIAS, geradas para respeitar a LGPD, mas calibradas pelo volume "
    "real de prisões, pela proporção real de adolescentes apreendidos e pelo mix real de crimes de cada "
    "delegacia. Quociente locacional (QL) = participação do crime no bairro / participação na cidade; QL>1 "
    "indica crime sobre-representado. Efeitos dos programas são premissas ilustrativas."
)

# Intenção da pergunta -> peso de cada tipo de documento na fusão final
INTENCOES = {
    "programa": r"\b(programas?|politicas?|projetos?|acoes|acao|iniciativas?|tratativa|solucao|apoio|cursos?|"
                r"renda|creche|tratamento|vagas?|aprendiz|qualificacao|como tirar|alternativa)\b",
    "insight": r"\b(perfil|perfis|faixa|quem sao|caracteristicas?|tipico)\b",
    "bairro": r"\b(criminalidade|violencia|situacao|bairros?|comunidades?|regiao|territorios?|registrad\w*|"
              r"indices?|seguranca)\b",
}
TIPOS = ("bairro", "programa", "insight", "ficha", "metodologia")

# Expansão de vocabulário (português coloquial -> termos da base)
SINONIMOS = {
    "assalto": "roubo", "assaltante": "roubo", "arrastao": "roubo", "furtar": "furto", "batedor": "furto",
    "golpe": "estelionato", "pix": "estelionato", "fraude": "estelionato", "droga": "trafico drogas",
    "boca": "trafico drogas", "vapor": "trafico drogas", "radinho": "trafico drogas", "morte": "homicidio",
    "assassinato": "homicidio", "matar": "homicidio", "agressao": "lesao corporal", "briga": "lesao corporal",
    "maria da penha": "lesao corporal ameaca domestica", "jovens": "jovem",
    "menor": "adolescente", "menores": "adolescente", "crianca": "adolescente", "favela": "comunidade",
    "morro": "comunidade", "reincidente": "passagens reincidente", "egresso": "passagens reincidente",
}


def sem_acento(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", s.lower()) if unicodedata.category(c) != "Mn")


@dataclass
class Doc:
    id: str
    tipo: str
    texto: str
    meta: dict = field(default_factory=dict)


@dataclass
class Resultado:
    doc: Doc
    score: float
    fontes: list[str]


def documentos(fichas: pd.DataFrame, resumo: pd.DataFrame) -> list[Doc]:
    docs = [Doc("metodologia", "metodologia", METODOLOGIA)]
    for p in PROGRAMAS.values():
        docs.append(Doc(p.codigo, "programa",
                        f"Programa {p.codigo} {p.nome} ({p.status}). Público: {p.publico}. {p.descricao} "
                        f"Custo R$ {p.custo_mes:.0f}/mês por pessoa. Redução estimada de reincidência "
                        f"{p.efeito:.0%}. Referência: {p.referencia}."))
    for _, r in resumo.iterrows():
        crimes = ", ".join(f"{c} {br(r[c])}" for c in CRIMES)
        docs.append(Doc(f"DP{int(r['cisp'])}", "bairro",
                        f"Bairro {r['bairro']} ({r['zona']}), {int(r['cisp'])}ª DP. Comunidades: "
                        f"{r['comunidades'] or 'não listadas'}. Últimos 12 meses (ISP real): {crimes}. "
                        f"Crime mais volumoso: {r['crime_mais_volumoso']}. Crime característico (QL): "
                        f"{r['crime_caracteristico']} ({r['ql_caracteristico']:.1f}x a média da cidade). "
                        f"Adolescentes apreendidos: {br(r['aaapai'] + r['cmba'])} "
                        f"({r['pct_adolescentes']:.0%} das prisões). Presos em flagrante: {br(r['apf'])}.",
                        {"bairro": r["bairro"], "zona": r["zona"]}))
    # cartões de insight agregados: dão ao RAG respostas prontas para perguntas "macro"
    for (fx, cr), g in fichas.groupby(["faixa_etaria", "crime"]):
        if len(g) < 15:
            continue
        top_b = g["bairro"].value_counts().head(3)
        docs.append(Doc(f"INS-{fx[:5]}-{cr[:6]}", "insight",
                        f"Insight: {cr} na faixa {fx}. {len(g)} fichas; passagens médias {g['passagens'].mean():.1f}; "
                        f"risco médio {g['risco'].mean():.0f}; {(~g['estuda']).mean():.0%} fora da escola; "
                        f"{g['trabalho'].isin(['Desempregado', 'Não trabalha']).mean():.0%} sem trabalho; renda pc "
                        f"mediana R$ {g['renda_familiar_pc'].median():.0f}. Bairros com mais casos: "
                        f"{', '.join(f'{b} ({n})' for b, n in top_b.items())}. Programa mais indicado: "
                        f"{PROGRAMAS[g['programa_principal'].mode()[0]].nome}.",
                        {"crime": cr, "faixa": fx}))
    for r in fichas.itertuples():
        docs.append(Doc(r.id, "ficha",
                        f"Ficha {r.id} {r.nome}. {r.descritivo} Crime: {r.crime} ({r.artigo}). Faixa: "
                        f"{r.faixa_etaria}. Perfil: {r.perfil}. Risco de reincidência {r.risco:.0f} ({r.nivel_risco}). "
                        f"Segmento {r.segmento}. Programas recomendados: "
                        f"{', '.join(PROGRAMAS[c].nome for c in r.programas)}.",
                        {"bairro": r.bairro, "zona": r.zona, "crime": r.crime, "faixa": r.faixa_etaria}))
    return docs


class Indice:
    """Índice híbrido: palavras + caracteres + LSA, fundidos por RRF, com MMR."""

    def __init__(self, docs: list[Doc], resumo: pd.DataFrame | None = None):
        self.docs = docs
        textos = [self._prep(d.texto) for d in docs]
        # Economia de memória (cabe em 512 MB): float32, vocabulário limitado e, para as fichas, n-gramas de
        # caracteres só do começo do texto (nome + local) — é ali que mora o erro de digitação que eles resolvem.
        self.v_pal = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1, max_features=60_000,
                                     dtype=np.float32)
        self.M_pal = self.v_pal.fit_transform(textos)
        textos_car = [t[:170] if d.tipo == "ficha" else t for d, t in zip(docs, textos)]
        self.v_car = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, max_features=80_000,
                                     dtype=np.float32)
        self.M_car = self.v_car.fit_transform(textos_car)
        k = min(120, self.M_pal.shape[1] - 1, len(docs) - 1)
        self.svd = TruncatedSVD(n_components=k, random_state=0)
        self.M_lsa = normalize(self.svd.fit_transform(self.M_pal)).astype(np.float32)
        self.tipos = np.array([d.tipo for d in docs])
        self.idx_tipo = {t: np.nonzero(self.tipos == t)[0] for t in TIPOS}
        # dicionário de entidades para entendimento da consulta
        self.entidades: dict[str, tuple[str, str]] = {}
        for d in docs:
            for chave in ("bairro", "crime", "faixa", "zona"):
                v = d.meta.get(chave)
                if v:
                    for parte in re.split(r"[/,()]", v):
                        p = sem_acento(parte.strip())
                        if len(p) >= 4 and p not in ("anos", "zona"):
                            self.entidades[p] = (chave, v)
        if resumo is not None:
            for _, r in resumo.iterrows():
                for com in str(r["comunidades"]).split(","):
                    p = sem_acento(com.strip())
                    if len(p) >= 4:
                        self.entidades[p] = ("bairro", r["bairro"])
                        self.entidades[p.replace("complexo da ", "").replace("complexo do ", "")] = ("bairro", r["bairro"])

    @staticmethod
    def _prep(t: str) -> str:
        t = sem_acento(t)
        t = re.sub(r"\b(\d{2}) (?:a|ate) (\d{2})\b", r"\1-\2", t)
        for k, v in SINONIMOS.items():
            t = re.sub(rf"\b{k}\b", f"{k} {v}", t)
        return t

    def entender(self, consulta: str) -> dict[str, set]:
        q = self._prep(consulta)
        achadas: dict[str, set] = {}
        for termo, (chave, valor) in self.entidades.items():
            if re.search(rf"\b{re.escape(termo)}s?\b", q):
                achadas.setdefault(chave, set()).add(valor)
        if "bairro" not in achadas:  # tolerância a erro de digitação ("copacbana", "mare")
            palavras = re.findall(r"[a-z0-9]+", q)
            for termo, (chave, valor) in self.entidades.items():
                if chave != "bairro" or len(termo) < 5:
                    continue
                n = len(termo.split())
                for i in range(len(palavras) - n + 1):
                    jan = " ".join(palavras[i:i + n])
                    if abs(len(jan) - len(termo)) <= 2 and SequenceMatcher(None, jan, termo).ratio() >= 0.86:
                        achadas.setdefault("bairro", set()).add(valor)
                        break
        return achadas

    @staticmethod
    def parece_nome(consulta: str) -> bool:
        """'Ana Souza Lima' -> True: todas as palavras capitalizadas (ou conectivos), 2 a 6 palavras."""
        pal = consulta.strip().split()
        conect = {"da", "de", "do", "dos", "das", "e"}
        return 2 <= len(pal) <= 6 and all(w[:1].isupper() or w.lower() in conect for w in pal)

    def pesos(self, consulta: str, ents: dict) -> dict[str, float]:
        """Peso de cada tipo de documento conforme a intenção da pergunta."""
        q = self._prep(consulta)
        w = {"bairro": 1.0, "programa": 1.0, "insight": 1.0, "ficha": 1.0, "metodologia": 0.3}
        quer = {k: bool(re.search(v, q)) for k, v in INTENCOES.items()}
        if quer["programa"]:
            w["programa"] = 2.2
        if "bairro" in ents or quer["bairro"]:
            w["bairro"] = 2.0
        if (quer["insight"] or "faixa" in ents) and "bairro" not in ents:
            w["insight"] = 2.0
        if "bairro" in ents and ("crime" in ents or "faixa" in ents) and not (quer["bairro"] or quer["programa"]):
            w["ficha"], w["bairro"] = 3.5, 1.2  # busca de casos concretos num território
        if self.parece_nome(consulta) and not any(quer.values()):
            w = {"bairro": 0.5, "programa": 0.3, "insight": 0.3, "ficha": 4.0, "metodologia": 0.1}
        if "metodolog" in q or "ficticia" in q or "fonte" in q:
            w["metodologia"] = 3.0
        return w

    def buscar(self, consulta: str, k: int = 8, tipo: str | None = None, modo: str = "hibrido") -> list[Resultado]:
        """modo: "hibrido" (padrão) ou um recuperador isolado — "palavras", "caracteres", "semântico"
        (usado pelo avaliador para medir o ganho do híbrido)."""
        q = self._prep(consulta)
        s_pal = linear_kernel(self.v_pal.transform([q]), self.M_pal).ravel()
        s_car = linear_kernel(self.v_car.transform([q]), self.M_car).ravel()
        s_lsa = (self.M_lsa @ normalize(self.svd.transform(self.v_pal.transform([q]))).ravel())
        ents = {} if self.parece_nome(consulta) else self.entender(consulta)
        mask = (self.tipos == tipo) if tipo else np.ones(len(self.docs), bool)

        rrf = np.zeros(len(self.docs))
        fontes = [[] for _ in self.docs]
        recuperadores = [(n, sc) for n, sc in (("palavras", s_pal), ("caracteres", s_car), ("semântico", s_lsa))
                         if modo == "hibrido" or n == modo]
        if modo != "hibrido":  # linha de base: um recuperador, ranking global simples
            sc = np.where(mask, recuperadores[0][1], -np.inf)
            ordem = [i for i in np.argsort(-sc)[:k] if sc[i] > 0]
            mx = sc[ordem[0]] if ordem else 1
            return [Resultado(self.docs[i], float(sc[i] / mx), [modo]) for i in ordem]

        # 1) RRF dentro de cada tipo (bairros não competem com 8 mil fichas no corte)
        for t in TIPOS:
            ids = self.idx_tipo[t]
            ids = ids[mask[ids]]
            if not len(ids):
                continue
            for nome, sc in recuperadores:
                ordem = ids[np.argsort(-sc[ids])][:200]
                for pos, i in enumerate(ordem):
                    if sc[i] <= 0:
                        break
                    rrf[i] += 1 / (60 + pos)
                    if pos < 20:
                        fontes[i].append(nome)
        # 2) boost por entidades reconhecidas (bairro/comunidade/crime/faixa citados)
        if ents:
            for i in np.nonzero(rrf)[0]:
                d = self.docs[i]
                hits = sum(1 for ch, vals in ents.items() if d.meta.get(ch) in vals)
                rrf[i] *= 1 + 0.6 * hits
        # 3) fusão entre tipos: peso da intenção / posição dentro do tipo
        w = self.pesos(consulta, ents)
        final = np.zeros(len(self.docs))
        for t in TIPOS:
            ids = self.idx_tipo[t]
            ids = ids[rrf[ids] > 0]
            for pos, i in enumerate(ids[np.argsort(-rrf[ids])][:40]):
                final[i] = w[t] / (2 + pos)
        cand = [i for i in np.argsort(-final)[:60] if final[i] > 0]
        escolhidos = self._mmr(cand, final, k, lamb=0.85)
        mx = final[escolhidos[0]] if escolhidos else 1
        return [Resultado(self.docs[i], float(final[i] / mx), fontes[i] or ["entidade"]) for i in escolhidos]

    def _mmr(self, cand: list[int], rel: np.ndarray, k: int, lamb: float = 0.72) -> list[int]:
        if not cand:
            return []
        V = self.M_lsa[cand]
        sim = V @ V.T
        r = rel[cand] / rel[cand].max()
        sel: list[int] = []
        resto = list(range(len(cand)))
        while resto and len(sel) < k:
            if not sel:
                j = int(np.argmax(r[resto]))
            else:
                pen = sim[np.ix_(resto, sel)].max(axis=1)
                j = int(np.argmax(lamb * r[resto] - (1 - lamb) * pen))
            sel.append(resto.pop(j))
        return [cand[i] for i in sel]
