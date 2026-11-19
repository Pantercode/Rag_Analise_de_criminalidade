"""Conclusões automáticas — uma por análise, recalculadas a cada filtro.

Cada função devolve {"achados": [...], "conclusao": "..."} com texto derivado
diretamente dos números (sem LLM), para o painel e o PDF serem reprodutíveis.
O agente Claude pode depois aprofundar a partir destes achados.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.charts import br
from src.classifier import PROGRAMAS
from src.isp_loader import CRIMES


def _pct(a, b) -> str:
    return f"{100 * a / b:.0f}%" if b else "0%"


def volume(f: pd.DataFrame) -> dict:
    if f.empty:
        return {"achados": [], "conclusao": "Nenhum caso com esses filtros. Remova um filtro para ver dados."}
    n = len(f)
    q25, q75 = f["idade"].quantile([0.25, 0.75])
    prim = (f["passagens"] <= 1).sum()
    nucleo = f.groupby(["crime"]).size().idxmax()
    grav_alta = (f["gravidade"] >= 7).sum()
    # núcleo de pressão (mesma premissa da cor do cubo: casos × risco médio)
    g = (f.assign(renda_b=pd.cut(f["renda_familiar_pc"], [0, 400, 800, 1600, 1e9],
                                 labels=["até R$ 400", "R$ 400–800", "R$ 800–1.600", "acima de R$ 1.600"]))
         .groupby(["faixa_etaria", "renda_b", "crime"], observed=True)
         .agg(n=("id", "size"), risco=("risco", "mean")))
    g["pressao"] = g["n"] * g["risco"]
    fx, rb, cr = g["pressao"].idxmax()
    pobres = (f["renda_familiar_pc"] < 800).mean()
    nucleo_txt = (f"Núcleo amarelo (maior pressão casos × risco): {cr.lower()}, {fx}, renda per capita {rb} — "
                  f"{g.loc[(fx, rb, cr), 'n']} casos com risco médio {g.loc[(fx, rb, cr), 'risco']:.0f}. "
                  f"{pobres:.0%} do recorte vive com menos de R$ 800 per capita.")
    return {
        "achados": [
            nucleo_txt,
            f"Metade dos casos está entre {q25:.0f} e {q75:.0f} anos (mediana {f['idade'].median():.0f}).",
            f"{_pct(prim, n)} têm 0 ou 1 passagem anterior — o núcleo do cubo é de pessoas no início da trajetória.",
            f"O crime que forma o núcleo mais denso é {nucleo.lower()}; {_pct(grav_alta, n)} dos casos têm gravidade alta (≥7).",
        ],
        "conclusao": (f"A concentração não está nos 'criminosos de carreira', e sim em jovens de {q25:.0f}–{q75:.0f} anos "
                      f"com poucas passagens: é exatamente a janela em que prevenção social custa menos e evita mais."
                      if prim / n > 0.5 else
                      f"A concentração está em pessoas já reincidentes: a prioridade é o egresso (Escritório Social) "
                      f"e a dissuasão focada, mais do que prevenção primária."),
    }


def cubo(f: pd.DataFrame) -> dict:
    g = (f.groupby(["faixa_etaria", "crime", "zona"]).agg(casos=("id", "size"), risco=("risco", "mean"))
         .reset_index())
    if g.empty:
        return {"achados": [], "conclusao": "Nenhum caso com esses filtros. Remova um filtro para ver dados."}
    top = g.sort_values("casos", ascending=False).head(3)
    perigo = g[g["casos"] >= 10].sort_values("risco", ascending=False).head(1)
    ach = [f"Maior cubo: {r.crime.lower()} · {r.faixa_etaria} · {r.zona} ({r.casos} casos, risco {r.risco:.0f})."
           for r in top.itertuples()]
    concl = "Os maiores cubos indicam onde investir em escala."
    if not perigo.empty:
        p = perigo.iloc[0]
        ach.append(f"Cubo mais vermelho (≥10 casos): {p.crime.lower()} · {p.faixa_etaria} · {p.zona} — risco médio {p.risco:.0f}.")
        concl = (f"Volume e risco não coincidem: o maior volume é {top.iloc[0].crime.lower()} na {top.iloc[0].zona}, "
                 f"mas o grupo mais crítico para reincidência é {p.crime.lower()} entre {p.faixa_etaria.split(' (')[0]} "
                 f"anos na {p.zona}. Programas de escala para o primeiro; acompanhamento intensivo e individual para o segundo.")
    return {"achados": ach, "conclusao": concl}


def faixa_crime(f: pd.DataFrame) -> dict:
    if f.empty:
        return {"achados": [], "conclusao": "Nenhum caso com esses filtros. Remova um filtro para ver dados."}
    ach = []
    for fx, g in f.groupby("faixa_etaria"):
        if len(g) >= 20:
            c = g["crime"].value_counts()
            ach.append(f"{fx}: predomina {c.index[0].lower()} ({_pct(c.iloc[0], len(g))}), seguido de {c.index[1].lower() if len(c) > 1 else '—'}.")
    adol = f[f["idade"] < 18]
    concl = "Cada faixa etária tem um crime dominante diferente — a política pública precisa ser segmentada por idade."
    if len(adol) >= 20:
        c = adol["crime"].value_counts()
        patr = adol["crime"].isin(["Roubo", "Furto"]).mean()
        concl = (f"Entre adolescentes, {c.index[0].lower()} lidera e {patr:.0%} dos atos são patrimoniais (roubo/furto). "
                 f"Isso aponta motivação econômica: renda protetiva à família + escola + aprendizagem tende a "
                 f"funcionar melhor que só resposta penal.")
    return {"achados": ach, "conclusao": concl}


def ql_bairros(resumo: pd.DataFrame) -> dict:
    ach, zona_assin = [], {}
    for c in ["Roubo", "Furto", "Tráfico de drogas", "Homicídio (CVLI)", "Estelionato", "Lesão corporal"]:
        col = f"QL_{c}"
        r = resumo.dropna(subset=[col]).sort_values(col, ascending=False).head(2)
        partes = [f"{x['bairro']}{' (' + x['comunidades'] + ')' if x['comunidades'] else ''} "
                  f"{br(x[col], 1)}× a média" for _, x in r.iterrows()]
        ach.append(f"{c} predomina em: " + "; ".join(partes))
        medias = resumo.groupby("zona")[col].mean().dropna()
        if len(medias):
            zona_assin[c] = medias.idxmax()
    vol = resumo.sort_values("total_ocorrencias", ascending=False).iloc[0]
    por_zona = {}
    for c, z in zona_assin.items():
        por_zona.setdefault(z, []).append(c.lower())
    assin = "; ".join(f"{z}: {', '.join(cs)}" for z, cs in por_zona.items())
    concl = (f"Volume absoluto engana: {vol['bairro']} tem o maior número de registros, mas o quociente "
             f"locacional mostra a 'assinatura' criminal de cada zona — {assin}. "
             f"A resposta deve ser desenhada por território, não com uma política única para a cidade.")
    return {"achados": ach, "conclusao": concl}


def _pct_var(v: float) -> str:
    """+12%, −9% ou 'estável' (evita o '-0%')."""
    return "estável" if abs(v) < 0.005 else f"{v:+.0%}".replace("-", "−")


def tendencia(isp: pd.DataFrame, resumo: pd.DataFrame) -> dict:
    cid = {}
    for c, col in CRIMES.items():
        atual = resumo[c].sum()
        ant = resumo[f"{col}_ant"].sum()
        if ant >= 30:  # mesmo corte do gráfico "o que sobe e o que cai"
            cid[c] = (atual - ant) / ant
    if not cid:
        return {"achados": [], "conclusao": "Poucos registros no recorte para comparar os dois anos."}
    s = pd.Series(cid).sort_values()
    onde = "na capital" if resumo["bairro"].nunique() >= 40 else (
        f"em {resumo['bairro'].iloc[0]}" if len(resumo) == 1 else "no recorte")
    ach = [f"{c}: {_pct_var(v)} vs. 12 meses anteriores" for c, v in s.items()]
    sobe, desce = s.index[-1], s.index[0]
    if s.iloc[-1] <= 0.005:
        concl = f"Nenhum crime cresceu {onde}; o que mais caiu foi {desce.lower()} ({_pct_var(s.iloc[0])})."
    elif s.iloc[0] >= -0.005:
        concl = (f"O crime que mais cresce {onde} é {sobe.lower()} ({_pct_var(s.iloc[-1])}) e nenhum caiu de forma "
                 f"relevante. Crescimento de {sobe.lower()} pede resposta preventiva imediata.")
    else:
        concl = (f"O crime que mais cresce {onde} é {sobe.lower()} ({_pct_var(s.iloc[-1])}) e o que mais cai é "
                 f"{desce.lower()} ({_pct_var(s.iloc[0])}). Crescimento de {sobe.lower()} pede resposta preventiva imediata.")
    return {"achados": ach, "conclusao": concl}


def adolescentes(resumo: pd.DataFrame) -> dict:
    r = resumo.assign(adol=resumo["aaapai"] + resumo["cmba"])
    top = r.sort_values("adol", ascending=False).head(3)
    pct = r.sort_values("pct_adolescentes", ascending=False).head(3)
    tot = r["adol"].sum()
    pres = (r["apf"] + r["aaapai"] + r["cmp"] + r["cmba"]).sum()
    return {
        "achados": [f"{br(tot)} adolescentes apreendidos na capital em 12 meses ({_pct(tot, pres)} de todas as prisões)."]
        + [f"Maior volume: {x.bairro}{' (' + x.comunidades + ')' if x.comunidades else ''} — {br(x.adol)}." for x in top.itertuples()]
        + [f"Maior proporção: {x.bairro} — {x.pct_adolescentes:.0%} das prisões são de adolescentes." for x in pct.itertuples()],
        "conclusao": (f"Os territórios {top.iloc[0]['bairro']} e {pct.iloc[0]['bairro']} devem receber primeiro o "
                      f"programa de jovens (Renda Protetiva + Volta à Escola + Aprendiz): ali a entrada de "
                      f"adolescentes no sistema é mais intensa."),
    }


def sankey(f: pd.DataFrame) -> dict:
    if f.empty:
        return {"achados": [], "conclusao": "Nenhum caso com esses filtros. Remova um filtro para ver dados."}
    pp = f["programa_principal"].value_counts()
    todos = f["programas"].explode().value_counts()
    ach = [f"{PROGRAMAS[c].nome} ({PROGRAMAS[c].status.lower()}): programa principal de {_pct(n, len(f))} das pessoas."
           for c, n in pp.head(4).items()]
    ach.append(f"Em média cada pessoa recebe {f['programas'].str.len().mean():.1f} recomendações combinadas.")
    novos = [c for c in todos.index if PROGRAMAS[c].status == "Proposta"]
    return {"achados": ach,
            "conclusao": f"{_pct(f['programa_principal'].map(lambda c: PROGRAMAS[c].status == 'Proposta').sum(), len(f))} "
                         f"dos casos dependem de programas que ainda não existem como política estruturada "
                         f"(ex.: {PROGRAMAS[novos[0]].nome}) — lacuna concreta a levar ao poder público."
            if novos else "Os programas existentes cobrem o perfil filtrado."}


def impacto(sim: pd.DataFrame) -> dict:
    if sim.empty:
        return {"achados": [], "conclusao": "Nenhum caso com esses filtros. Remova um filtro para ver dados."}
    custo, evit, econ = sim["custo_anual"].sum(), sim["reincidencias_evitadas"].sum(), sim["custo_prisional_evitado"].sum()
    best = sim.sort_values("retorno_por_real", ascending=False).iloc[0]
    return {
        "achados": [f"Custo anual estimado do pacote: R$ {br(custo / 1e6, 1)} milhões.",
                    f"Reincidências evitadas estimadas: {br(evit)} pessoas.",
                    f"Custo prisional evitado: R$ {br(econ / 1e6, 1)} milhões (premissas ajustáveis no .env).",
                    f"Melhor retorno: {best['programa']} — R$ {best['retorno_por_real']:.2f} evitados por real investido."],
        "conclusao": (f"Com as premissas atuais, cada R$ 1 no pacote evita R$ {econ / custo:.2f} em custo prisional"
                      f"{', ou seja, o pacote se paga' if econ >= custo else ''}. "
                      f"Comece por {best['programa']}, de maior retorno, e avalie com grupo de comparação antes de escalar."),
    }


def geral(f: pd.DataFrame, resumo: pd.DataFrame, sim: pd.DataFrame) -> str:
    if f.empty:
        return "Sem dados para o filtro atual."
    jov = (f["idade"] < 25).mean()
    patr = f["crime"].isin(["Roubo", "Furto"]).mean()
    best = sim.sort_values("retorno_por_real", ascending=False).iloc[0]["programa"] if not sim.empty else "—"
    return (f"{jov:.0%} dos casos analisados envolvem pessoas com menos de 25 anos e {patr:.0%} são crimes "
            f"patrimoniais. O padrão é de jovens, primários e com motivação econômica, concentrados em "
            f"territórios específicos. A recomendação é um pacote territorializado: renda protetiva + escola "
            f"+ aprendizagem para adolescentes; qualificação e trabalho para jovens adultos; grupos reflexivos "
            f"para violência doméstica; e dissuasão focada para o pequeno grupo armado. Prioridade de "
            f"implantação: {best}.")
