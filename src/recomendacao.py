"""Recomendação final do recorte: junta diagnóstico, perfil, programas e simulação numa
decisão única — onde agir, para quem, o que fazer, quanto custa, como medir e o plano de 90 dias."""
from __future__ import annotations

from collections import Counter

import pandas as pd

from src import diagnostico, insights
from src.charts import br
from src.classifier import PROGRAMAS, simular_impacto

EIXO_PROGRAMA = {"P1": "Proteção social", "P2": "Trabalho e renda", "P3": "Trabalho e renda", "P4": "Educação",
                 "P5": "Trabalho e renda", "P6": "Proteção social", "P7": "Saúde", "P8": "Proteção social",
                 "P9": "Segurança e justiça", "P10": "Segurança e justiça", "P11": "Educação"}
SECRETARIA = {"Educação": "Educação", "Trabalho e renda": "Trabalho e Renda", "Urbanismo": "Urbanismo/Obras",
              "Saúde": "Saúde", "Proteção social": "Assistência Social", "Segurança e justiça": "Segurança Pública"}


def gerar(fichas: pd.DataFrame, resumo_rec: pd.DataFrame, resumo_cidade: pd.DataFrame, fichas_cidade: pd.DataFrame,
          orcamento_mi: float = 3.0, filtros: str = "Toda a capital") -> dict | None:
    if fichas.empty or resumo_rec.empty:
        return None
    bairros = list(resumo_rec["bairro"]) if len(resumo_rec) < len(resumo_cidade) else None
    ds = diagnostico.diagnosticar(resumo_cidade, fichas_cidade, bairros=bairros, top=3)
    ds = sorted(ds, key=lambda d: -d.pressao)[:3]

    # para quem: o núcleo de maior pressão (casos x risco)
    g = (fichas.groupby(["faixa_etaria", "crime"]).agg(n=("id", "size"), risco=("risco", "mean"))
         .assign(p=lambda x: x["n"] * x["risco"]).sort_values("p", ascending=False))
    fx, cr = g.index[0]
    nucleo = fichas[(fichas["faixa_etaria"] == fx) & (fichas["crime"] == cr)]
    jovem = nucleo["idade"].median() < 25
    if jovem:
        fora, rot_esc = (~nucleo["estuda"]).mean(), "fora da escola"
    else:
        fora = nucleo["escolaridade"].isin(["Fundamental incompleto", "Fundamental completo", "Médio incompleto"]).mean()
        rot_esc = "sem ensino médio completo"
    sem_trab = nucleo["trabalho"].isin(["Desempregado", "Não trabalha"]).mean()
    cod_nucleo = nucleo["programa_principal"].mode()[0]
    prog_nucleo = PROGRAMAS[cod_nucleo].nome

    # o que fazer: programas financiados pelo orçamento + ações estruturais mais recorrentes
    s = insights.alocar(simular_impacto(fichas), orcamento_mi * 1e6)
    h = insights.historia(s)
    fin = s[s["fracao"] > 0].head(3)
    acoes = Counter()
    exemplo = {}
    for d in ds:
        for a in d.acoes:
            if a.prioridade == "Alta":
                acoes[(a.eixo, a.acao)] += 1
                exemplo.setdefault((a.eixo, a.acao), a)
    top_acoes = [exemplo[k] for k, _ in acoes.most_common(3)] or [a for d in ds for a in d.acoes][:3]
    acao_publico = diagnostico.Acao(
        EIXO_PROGRAMA.get(cod_nucleo, "Proteção social"),
        f"{prog_nucleo} para {fx.split(' (')[0]} anos ligados a {cr.lower()}: {PROGRAMAS[cod_nucleo].descricao}",
        "", "Alta", "Reincidência do público atendido em 12 meses")
    top_acoes = [acao_publico] + [a for a in top_acoes if a.acao.split(':')[0] != prog_nucleo][:2]
    eixos = list(dict.fromkeys(a.eixo for a in top_acoes))
    secretarias = [SECRETARIA.get(e, e) for e in eixos if e != "Segurança e justiça"][:3]
    piloto_b = ds[0].bairro if ds else (bairros[0] if bairros else "território de maior pressão")
    prog1 = prog_nucleo

    titulo = (f"Comece por {', '.join(d.bairro.split('/')[0].strip() for d in ds[:2])}: "
              f"{prog1} para {fx.split(' (')[0]} anos ligados a {cr.lower()}")
    return {
        "titulo": titulo,
        "onde": [{"bairro": d.bairro, "comunidades": d.comunidades, "pressao": d.pressao, "assinatura": d.assinatura}
                 for d in ds],
        "quem": {"faixa": fx, "crime": cr, "n": int(len(nucleo)), "risco": float(nucleo["risco"].mean()),
                 "fora_escola": float(fora), "sem_trabalho": float(sem_trab),
                 "texto": (f"{br(len(nucleo))} casos de {cr.lower()} entre {fx.split(' (')[0]} anos: "
                           f"{fora:.0%} {rot_esc}, {sem_trab:.0%} sem trabalho, risco médio "
                           f"{br(nucleo['risco'].mean(), 0)}/100.")},
        "programas": [{"nome": r["programa"], "status": PROGRAMAS[r["codigo"]].status,
                       "pessoas": float(r["pessoas_fin"]), "custo": float(r["custo_anual_fin"]),
                       "retorno": float(r["retorno_por_real"]), "parcial": bool(r["fracao"] < 0.999)}
                      for _, r in fin.iterrows()],
        "acoes": [{"eixo": a.eixo, "acao": a.acao, "indicador": a.indicador} for a in top_acoes],
        "impacto": {k: float(v) for k, v in h.items()},
        "orcamento_mi": orcamento_mi,
        "plano": [
            ("Mês 1 · pactuar", f"Reunir {', '.join(secretarias) + ' e ' if secretarias else ''}Segurança Pública; validar a lista de "
                                f"territórios ({', '.join(d.bairro.split('/')[0].strip() for d in ds)}) e o público "
                                f"prioritário com dados reais de atendimento."),
            ("Mês 2 · começar pequeno", f"Piloto de {prog1} em {piloto_b} com um grupo de comparação "
                                        f"(território parecido sem o programa) para medir o efeito de verdade."),
            ("Mês 3 · medir e decidir", f"Primeira leitura dos indicadores ({top_acoes[0].indicador.lower() if top_acoes else 'reincidência'}); "
                                        f"escalar o que funcionou e redirecionar o restante do orçamento."),
        ],
        "cuidados": [
            "As fichas individuais são fictícias: confirme o público com a base real do órgão antes de executar.",
            "Os efeitos dos programas são premissas; o piloto com grupo de comparação existe para medi-los.",
            "Fale do território sem estigmatizar moradores: o alvo é a dinâmica criminal, não a comunidade.",
        ],
        "filtros": filtros,
    }
