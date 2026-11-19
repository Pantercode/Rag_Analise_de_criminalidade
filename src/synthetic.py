"""Fichas individuais FICTÍCIAS calibradas pelos números REAIS do ISP-RJ.

Os dados abertos não identificam pessoas (e não devem: LGPD art. 11 / dados
sensíveis). Para demonstrar o pipeline ponta a ponta — nome, idade, local da
prisão, número de passagens e descritivo — geramos fichas sintéticas cuja
distribuição respeita, por delegacia:
  * o volume real de prisões (apf + aaapai + mandados cumpridos);
  * a proporção real de adolescentes apreendidos;
  * o mix real de ocorrências, ponderado pela chance de prisão de cada crime.

Para usar dados reais de um órgão conveniado, basta substituir `gerar_fichas`
por um loader com as mesmas colunas (ver COLUNAS).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from faker import Faker

import config
from src.isp_loader import janela

COLUNAS = [
    "id", "nome", "idade", "faixa_etaria", "sexo", "cisp", "bairro", "zona", "local_prisao",
    "crime", "artigo", "passagens", "data_prisao", "escolaridade", "estuda", "trabalho",
    "renda_familiar_pc", "uso_substancia", "filhos", "arma", "descritivo",
]

# Chance relativa de uma ocorrência virar prisão (premissa; ajuste se tiver dado oficial)
TAXA_PRISAO = {
    "Roubo": 0.08, "Furto": 0.05, "Tráfico de drogas": 1.0, "Posse de drogas": 0.9,
    "Homicídio (CVLI)": 0.15, "Lesão corporal": 0.15, "Estelionato": 0.03, "Ameaça": 0.08,
}
# Quanto cada crime "puxa" para adolescentes, relativo à média do local
FATOR_ADOLESCENTE = {
    "Roubo": 1.4, "Furto": 1.0, "Tráfico de drogas": 1.5, "Posse de drogas": 0.9,
    "Homicídio (CVLI)": 0.7, "Lesão corporal": 0.5, "Estelionato": 0.2, "Ameaça": 0.3,
}
IDADE_ADULTO = {  # (média, desvio)
    "Roubo": (25, 6), "Furto": (31, 10), "Tráfico de drogas": (23, 5), "Posse de drogas": (27, 8),
    "Homicídio (CVLI)": (27, 7), "Lesão corporal": (34, 10), "Estelionato": (37, 11), "Ameaça": (38, 11),
}
ARTIGO = {
    "Roubo": "Art. 157 CP", "Furto": "Art. 155 CP", "Tráfico de drogas": "Art. 33 Lei 11.343/06",
    "Posse de drogas": "Art. 28 Lei 11.343/06", "Homicídio (CVLI)": "Art. 121 CP",
    "Lesão corporal": "Art. 129 CP", "Estelionato": "Art. 171 CP", "Ameaça": "Art. 147 CP",
}
MODUS = {
    "Roubo": ["abordou pedestre e levou o celular", "assaltou passageiros em ônibus",
              "rendeu motorista de aplicativo", "roubou comércio local", "participou de arrastão"],
    "Furto": ["furtou celular em aglomeração", "furtou fios de cobre", "furtou mercadorias de supermercado",
              "furtou bicicleta estacionada", "furtou objetos de veículo"],
    "Tráfico de drogas": ["foi flagrado com porções embaladas para venda", "atuava como 'vapor' em ponto de venda",
                          "atuava como olheiro (radinho) do ponto de venda", "transportava carga de entorpecentes"],
    "Posse de drogas": ["foi abordado portando pequena quantidade para consumo"],
    "Homicídio (CVLI)": ["envolveu-se em disputa territorial armada", "cometeu homicídio após briga",
                         "participou de execução ligada a dívida"],
    "Lesão corporal": ["agrediu companheira em contexto doméstico", "envolveu-se em briga em bar",
                       "agrediu vizinho em conflito"],
    "Estelionato": ["aplicou golpe do falso PIX", "aplicou golpe do WhatsApp clonado",
                    "usou cartão de terceiros", "aplicou golpe do falso empréstimo"],
    "Ameaça": ["ameaçou ex-companheira", "ameaçou vizinho", "ameaçou colega de trabalho"],
}
ARMADO = {"Roubo": 0.55, "Homicídio (CVLI)": 0.9, "Tráfico de drogas": 0.25}


def faixa_etaria(idade: int) -> str:
    if idade < 18:
        return "12-17 (adolescente)"
    if idade < 25:
        return "18-24 (jovem)"
    if idade < 30:
        return "25-29 (jovem adulto)"
    if idade < 45:
        return "30-44 (adulto)"
    if idade < 60:
        return "45-59 (maduro)"
    return "60+ (idoso)"


FAIXAS = ["12-17 (adolescente)", "18-24 (jovem)", "25-29 (jovem adulto)",
          "30-44 (adulto)", "45-59 (maduro)", "60+ (idoso)"]


def gerar_fichas(resumo: pd.DataFrame, isp: pd.DataFrame, n: int = config.N_FICHAS,
                 seed: int = config.SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    fake = Faker("pt_BR")
    Faker.seed(seed)
    crimes = list(TAXA_PRISAO)
    # pobreza relativa (proxy): zonas e presença de comunidades
    pobreza_zona = {"Zona Sul": 0.35, "Centro": 0.5, "Zona Norte": 0.65, "Zona Oeste": 0.7}

    presos = (resumo["apf"] + resumo["aaapai"] + resumo["cmp"] + resumo["cmba"]).clip(lower=1)
    p_dp = (presos / presos.sum()).to_numpy()
    idx_dp = rng.choice(len(resumo), size=n, p=p_dp)
    datas = janela(isp)["data"].drop_duplicates().sort_values().to_list()

    linhas = []
    for i, k in enumerate(idx_dp):
        dp = resumo.iloc[k]
        mix = np.array([dp[c] * TAXA_PRISAO[c] for c in crimes], dtype=float) + 1e-6
        crime = crimes[rng.choice(len(crimes), p=mix / mix.sum())]
        p_adol = min(0.85, float(dp["pct_adolescentes"]) * FATOR_ADOLESCENTE[crime] * 1.6)
        if rng.random() < p_adol:
            idade = int(rng.integers(12, 18) if rng.random() < 0.3 else rng.integers(15, 18))
        else:
            mu, sd = IDADE_ADULTO[crime]
            idade = int(np.clip(rng.normal(mu, sd), 18, 75))
        com = [c.strip() for c in dp["comunidades"].split(",") if c.strip()]
        pobre = pobreza_zona[dp["zona"]] + (0.15 if com else 0)
        local = rng.choice(com) if com and rng.random() < 0.55 else dp["bairro"].split("/")[0].strip()

        # passagens anteriores cresce com a idade e com crimes de "carreira"
        base = max(0.0, (idade - 14) / 6) * (1.4 if crime in ("Roubo", "Tráfico de drogas", "Furto") else 0.7)
        passagens = int(rng.poisson(base * 0.6))
        if idade < 18:
            passagens = min(passagens, 4)

        if idade < 18:
            esc = rng.choice(["Fundamental incompleto", "Médio incompleto"], p=[0.7, 0.3])
            estuda = bool(rng.random() < 0.45)
            trabalho = rng.choice(["Não trabalha", "Informal"], p=[0.75, 0.25])
        else:
            esc = rng.choice(["Fundamental incompleto", "Fundamental completo", "Médio incompleto",
                              "Médio completo", "Superior"],
                             p=np.array([0.42, 0.18, 0.18, 0.18, 0.04]) if crime != "Estelionato"
                             else np.array([0.1, 0.15, 0.2, 0.4, 0.15]))
            estuda = bool(rng.random() < 0.08)
            trabalho = rng.choice(["Desempregado", "Informal", "Formal"],
                                  p=[0.45 * pobre / 0.6, 0.45, 1 - 0.45 - 0.45 * pobre / 0.6]
                                  if pobre < 0.75 else [0.5, 0.4, 0.1])
        renda = float(np.round(np.clip(rng.lognormal(np.log(900 * (1.6 - pobre)), 0.55), 80, 15000), -1))
        uso = bool(rng.random() < (0.85 if crime == "Posse de drogas" else 0.3))
        filhos = int(rng.poisson(0.2 if idade < 18 else 1.1))
        arma = bool(rng.random() < ARMADO.get(crime, 0.05))
        p_fem = 0.30 if crime == "Estelionato" else 0.07
        sexo = "F" if rng.random() < p_fem else "M"
        nome = f"{fake.first_name_female() if sexo == 'F' else fake.first_name_male()} {fake.last_name()} {fake.last_name()}"
        data = datas[int(rng.integers(len(datas)))] + pd.Timedelta(days=int(rng.integers(0, 28)))
        artigo = ARTIGO[crime] if idade >= 18 else f"Ato infracional análogo ao {ARTIGO[crime]} (ECA)"
        tipo_prisao = ("Apreendida" if idade < 18 else "Presa") if sexo == "F" else ("Apreendido" if idade < 18 else "Preso")
        modus = rng.choice(MODUS[crime])
        desc = (
            f"{tipo_prisao} em {local} ({dp['bairro']}, {dp['zona']}, {int(dp['cisp'])}ª DP) em "
            f"{data:%d/%m/%Y}: {modus}{', portando arma' if arma else ''}. "
            f"{idade} anos, {passagens} passagem(ns) anterior(es). Escolaridade: {esc.lower()}; "
            f"{'estuda' if estuda else 'fora da escola'}; trabalho: {trabalho.lower()}; "
            f"renda familiar per capita R$ {renda:.0f}"
            f"{'; relata uso de substâncias' if uso else ''}"
            f"{f'; {filhos} filho(s)' if filhos else ''}."
        )
        linhas.append({
            "id": f"F{i:05d}", "nome": f"{nome} (fictício)", "idade": idade,
            "faixa_etaria": faixa_etaria(idade), "sexo": sexo, "cisp": int(dp["cisp"]),
            "bairro": dp["bairro"], "zona": dp["zona"], "local_prisao": local, "crime": crime,
            "artigo": artigo, "passagens": passagens, "data_prisao": data, "escolaridade": esc,
            "estuda": estuda, "trabalho": trabalho, "renda_familiar_pc": renda,
            "uso_substancia": uso, "filhos": filhos, "arma": arma, "descritivo": desc,
        })
    return pd.DataFrame(linhas, columns=COLUNAS)
