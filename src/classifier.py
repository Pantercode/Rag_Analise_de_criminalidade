"""Classificação dos indivíduos e recomendação de programas sociais.

Três camadas:
1. Perfil (regras interpretáveis): por que a pessoa está ali?
2. Risco de reincidência (0-100): quão urgente é intervir?
3. Segmento (K-Means): grupos que surgem dos dados, sem rótulo prévio.

Em cima disso, um motor de regras recomenda programas sociais e um simulador
estima custo x reincidências evitadas. Os efeitos dos programas são PREMISSAS
ilustrativas — devem ser calibrados com avaliações de impacto reais.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

import config

GRAVIDADE = {
    "Homicídio (CVLI)": 10, "Roubo": 7, "Tráfico de drogas": 6, "Lesão corporal": 5,
    "Estelionato": 4, "Ameaça": 3, "Furto": 3, "Posse de drogas": 1,
}


@dataclass(frozen=True)
class Programa:
    codigo: str
    nome: str
    status: str  # "Existente" (política pública real) ou "Proposta"
    publico: str
    descricao: str
    custo_mes: float  # R$ por pessoa
    efeito: float  # redução relativa estimada da reincidência (premissa)
    referencia: str


PROGRAMAS: dict[str, Programa] = {p.codigo: p for p in [
    Programa("P1", "Renda Protetiva Familiar", "Proposta",
             "Famílias de adolescentes/jovens apreendidos por crime patrimonial com baixa renda",
             "Transferência mensal à família condicionada à frequência escolar e acompanhamento no "
             "CREAS. Ataca a motivação econômica do roubo/furto sem premiar o ato.",
             600, 0.25, "Complementar ao Bolsa Família / CadÚnico; ECA art. 101 e 129"),
    Programa("P2", "Jovem Aprendiz Prioritário", "Existente",
             "Adolescentes 14+ e jovens até 24 anos",
             "Vaga prioritária na cota de aprendizagem para egressos de medida socioeducativa.",
             900, 0.20, "Lei 10.097/2000 (Lei da Aprendizagem)"),
    Programa("P3", "Rota de Saída do Tráfico", "Proposta",
             "Adolescentes e jovens no varejo de drogas (vapor, olheiro)",
             "Mentoria por egressos, esporte e cultura no território, bolsa-estágio de 12 meses "
             "com salário competitivo frente ao 'pagamento' do tráfico.",
             1000, 0.22, "Inspirado em programas de saída de grupos armados (ex.: Cure Violence)"),
    Programa("P4", "Volta à Escola + EJA", "Existente",
             "Fora da escola ou com fundamental incompleto, até 29 anos",
             "Busca ativa escolar e matrícula em EJA com bolsa de permanência.",
             300, 0.15, "LDB art. 37 (EJA); Busca Ativa Escolar (UNICEF/UNDIME)"),
    Programa("P5", "Qualificação + Frente de Trabalho", "Proposta",
             "Jovens e adultos desempregados/informais em crimes patrimoniais",
             "Curso profissionalizante de 6 meses com bolsa e encaminhamento a vagas.",
             1200, 0.18, "Integra SINE e Pronatec"),
    Programa("P6", "Grupos Reflexivos para Autores", "Existente",
             "Autores de lesão corporal e ameaça, especialmente violência doméstica",
             "Frequência obrigatória a grupos de responsabilização e reeducação.",
             150, 0.20, "Lei 11.340/2006 art. 22, VI e VII (incluídos pela Lei 13.984/2020)"),
    Programa("P7", "Cuidado em Saúde Mental e AD", "Existente",
             "Pessoas com uso problemático de substâncias",
             "Encaminhamento ao CAPS AD com redução de danos e acompanhamento.",
             400, 0.15, "Rede de Atenção Psicossocial (Portaria GM/MS 3.088/2011)"),
    Programa("P8", "Escritório Social (egressos)", "Existente",
             "Adultos com 3 ou mais passagens",
             "Atendimento integrado ao egresso: documentação, trabalho, moradia, saúde.",
             500, 0.15, "Programa Fazendo Justiça / CNJ"),
    Programa("P9", "Dissuasão Focada + Mediação", "Proposta",
             "Envolvidos em violência letal ou crimes com arma",
             "Abordagem direta dos poucos indivíduos que concentram a violência: oferta de saída "
             "+ aviso de consequência + mediação de conflitos no território.",
             700, 0.20, "Modelo 'Focused Deterrence' (Boston Ceasefire); Pacto pela Vida (PE)"),
    Programa("P10", "Justiça Restaurativa + Letramento Digital", "Proposta",
             "Autores de estelionato/golpes digitais",
             "Círculos restaurativos com reparação às vítimas e formação em tecnologia lícita.",
             200, 0.15, "Resolução CNJ 225/2016 (Justiça Restaurativa)"),
    Programa("P11", "Primeira Infância Protegida", "Proposta",
             "Filhos de pessoas presas, em famílias de baixa renda",
             "Acompanhamento dos filhos (creche, saúde, assistência) para quebrar o ciclo "
             "intergeracional.",
             350, 0.10, "Marco Legal da Primeira Infância (Lei 13.257/2016)"),
]}


def perfil(r: pd.Series) -> str:
    if r["passagens"] >= 5:
        return "Reincidente crônico"
    if r["idade"] < 18:
        return "Ingresso precoce (adolescente)"
    return {
        "Roubo": "Patrimonial por subsistência" if r["renda_familiar_pc"] < 700 else "Patrimonial violento",
        "Furto": "Patrimonial por subsistência",
        "Tráfico de drogas": "Varejo de drogas",
        "Posse de drogas": "Dependência química",
        "Homicídio (CVLI)": "Violência letal",
        "Lesão corporal": "Violência interpessoal/doméstica",
        "Ameaça": "Violência interpessoal/doméstica",
        "Estelionato": "Fraude digital/estelionato",
    }[r["crime"]]


def risco_reincidencia(df: pd.DataFrame) -> pd.Series:
    """Índice 0-100 (heurístico e transparente; substituir por modelo validado se houver desfecho real)."""
    s = (
        np.minimum(df["passagens"], 8) * 6
        + np.clip(30 - df["idade"], 0, 18) * 1.2
        + (~df["estuda"]).astype(int) * 8
        + df["trabalho"].isin(["Desempregado", "Não trabalha"]).astype(int) * 10
        + df["uso_substancia"].astype(int) * 8
        + df["arma"].astype(int) * 8
        + (df["renda_familiar_pc"] < 600).astype(int) * 6
    )
    return s.clip(0, 100).round(0)


def recomendar(r: pd.Series) -> list[str]:
    rec: list[str] = []
    patrimonial = r["crime"] in ("Roubo", "Furto")
    baixa_renda = r["renda_familiar_pc"] < 700
    if r["idade"] < 18:
        if r["crime"] == "Tráfico de drogas":
            rec += ["P3", "P1"]
        elif patrimonial:
            rec += ["P1"]
        rec += ["P4"]
        if r["idade"] >= 14:
            rec += ["P2"]
    elif r["idade"] < 30:
        if r["crime"] == "Tráfico de drogas":
            rec += ["P3", "P5"]
        if patrimonial and r["trabalho"] != "Formal":
            rec += ["P5"]
            if baixa_renda:
                rec += ["P1"]
        if r["idade"] <= 24:
            rec += ["P2"]
    elif patrimonial and r["trabalho"] != "Formal":
        rec += ["P5"]
    if r["crime"] in ("Lesão corporal", "Ameaça"):
        rec += ["P6"]
    if r["uso_substancia"] or r["crime"] == "Posse de drogas":
        rec += ["P7"]
    if r["crime"] == "Homicídio (CVLI)" or r["arma"]:
        rec += ["P9"]
    if r["crime"] == "Estelionato":
        rec += ["P10"]
    if r["idade"] >= 18 and r["passagens"] >= 3:
        rec += ["P8"]
    if r["idade"] < 30 and (not r["estuda"]) and r["escolaridade"] == "Fundamental incompleto":
        rec += ["P4"]
    if r["filhos"] > 0 and r["renda_familiar_pc"] < 800:
        rec += ["P11"]
    return list(dict.fromkeys(rec)) or ["P8" if r["passagens"] >= 3 else "P4"]


def segmentar(df: pd.DataFrame, k: int = 5, seed: int = config.SEED) -> pd.Series:
    X = pd.DataFrame({
        "idade": df["idade"], "passagens": df["passagens"], "gravidade": df["gravidade"],
        "renda": np.log1p(df["renda_familiar_pc"]), "uso": df["uso_substancia"].astype(int),
        "arma": df["arma"].astype(int), "risco": df["risco"],
    })
    lab = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(StandardScaler().fit_transform(X))
    nomes = {}
    for c in range(k):
        g = df[lab == c]
        nomes[c] = (f"S{c + 1}: {g['crime'].mode()[0]}, ~{g['idade'].median():.0f} anos, "
                    f"{g['passagens'].mean():.1f} passagens")
    return pd.Series([nomes[c] for c in lab], index=df.index)


def classificar(fichas: pd.DataFrame) -> pd.DataFrame:
    df = fichas.copy()
    df["gravidade"] = df["crime"].map(GRAVIDADE) + df["arma"].astype(int) * 2
    df["risco"] = risco_reincidencia(df)
    df["nivel_risco"] = pd.cut(df["risco"], [-1, 27, 44, 101], labels=["Baixo", "Médio", "Alto"]).astype(str)
    df["perfil"] = df.apply(perfil, axis=1)
    df["programas"] = df.apply(recomendar, axis=1)
    df["programa_principal"] = df["programas"].str[0]
    df["segmento"] = segmentar(df)
    return df


def simular_impacto(df: pd.DataFrame, taxa_reincidencia_base: float = 0.42) -> pd.DataFrame:
    """Custo anual x reincidências evitadas x custo prisional evitado, por programa principal.

    taxa_reincidencia_base: ~42% (ordem de grandeza do estudo DEPEN/UFPE 2022 de reincidência
    em até 5 anos). Modulada pelo índice de risco individual.
    """
    linhas = []
    for cod, g in df.groupby("programa_principal"):
        p = PROGRAMAS[cod]
        prob = taxa_reincidencia_base * (0.5 + g["risco"] / 100)
        evitadas = float((prob.clip(0, 0.95) * p.efeito).sum())
        custo = len(g) * p.custo_mes * 12
        economia = evitadas * config.CUSTO_PRESO_MES * config.MESES_PENA_MEDIA
        linhas.append({
            "codigo": cod, "programa": p.nome, "status": p.status, "pessoas": len(g),
            "custo_anual": custo, "reincidencias_evitadas": round(evitadas, 1),
            "custo_prisional_evitado": economia, "retorno_por_real": economia / custo if custo else 0,
        })
    return pd.DataFrame(linhas).sort_values("pessoas", ascending=False).reset_index(drop=True)
