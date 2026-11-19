"""Gráficos "insight-first": cada função devolve (figura, manchete).

A manchete é a conclusão do gráfico calculada dos dados (muda com o filtro) e
vira o título do card. Os gráficos destacam só o que sustenta a manchete; o
resto fica em cinza.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

import config
from src.charts import TEMAS, _layout, br, vazio
from src.classifier import PROGRAMAS
from src.isp_loader import CRIMES

SOBE, DESCE, NEUTRO = "#e66767", "#1fa896", "#3a4744"


def _neutro(tema: str) -> str:
    return "#c3c2b7" if tema == "light" else NEUTRO


def _destaque(tema: str) -> str:
    return "#1c5cab" if tema == "light" else "#2ee6c5"
CURTO = {"Homicídio (CVLI)": "Homicídio", "Tráfico de drogas": "Tráfico", "Lesão corporal": "Lesão corporal"}


def _rotulo_bairro(r) -> str:
    com = f" · {r['comunidades'].split(',')[0]}" if r["comunidades"] else ""
    return f"{r['bairro'].split('/')[0].strip()}{com}"


# ------------------------------------------------------------------ o que sobe e o que cai
def variacao_crimes(res: pd.DataFrame, tema: str = "meely"):
    t = TEMAS[tema]
    linhas = []
    for c, col in CRIMES.items():
        atual, ant = res[c].sum(), res[f"{col}_ant"].sum()
        if ant >= 30:
            linhas.append((c, (atual - ant) / ant, atual, ant))
    d = pd.DataFrame(linhas, columns=["crime", "var", "atual", "ant"]).sort_values("var")
    if d.empty:
        return vazio(tema, "Poucos registros para comparar os dois anos", 380), "Sem dados suficientes para variação"
    cores = [SOBE if v > 0.02 else DESCE if v < -0.02 else _neutro(tema) for v in d["var"]]
    fig = go.Figure(go.Bar(
        x=d["var"] * 100, y=[CURTO.get(c, c) for c in d["crime"]], orientation="h",
        marker=dict(color=cores, cornerradius=4),
        text=[("estável" if abs(v) < 0.005 else f"{v:+.0%}".replace("-", "−")) + f" · {br(a)}"
              for v, a in zip(d["var"], d["atual"])], textposition="outside",
        textfont=dict(color=t["ink2"], size=11), cliponaxis=False,
        customdata=np.c_[d["ant"], d["atual"]],
        hovertemplate="%{y}<br>%{customdata[0]:,.0f} → %{customdata[1]:,.0f} registros<br>%{x:+.1f}%"
                      "<br><i>clique para filtrar este crime</i><extra></extra>"))
    fig.update_layout(dragmode=False)
    fig.add_vline(x=0, line=dict(color=t["axis"], width=1))
    lim = float(d["var"].abs().max()) * 100 * 1.6
    fig.update_xaxes(title="variação: últimos 12 meses vs. 12 meses anteriores (%)", ticksuffix="%", range=[-lim, lim])
    _layout(fig, tema, "", 380)
    sobe, desce = d.iloc[-1], d.iloc[0]
    fmt = lambda v: "estável" if abs(v) < 0.005 else f"{v:+.0%}".replace("-", "−")
    if desce["var"] < -0.005:
        manchete = (f"{CURTO.get(sobe.crime, sobe.crime)} é o que mais cresce ({fmt(sobe['var'])}); "
                    f"{CURTO.get(desce.crime, desce.crime).lower()} é o que mais cai ({fmt(desce['var'])})")
    else:
        manchete = f"{CURTO.get(sobe.crime, sobe.crime)} é o que mais cresce ({fmt(sobe['var'])}); nenhum crime caiu"
    return fig, manchete


# ------------------------------------------------------------------ ranking do crime escolhido
def ranking_crime(res: pd.DataFrame, crime: str, tema: str = "meely", n: int = 12):
    t = TEMAS[tema]
    col = f"QL_{crime}"
    r = res.dropna(subset=[col]).sort_values(col, ascending=False).head(n)
    if r.empty:
        return (vazio(tema, f"Menos de 20 registros de {crime.lower()} no recorte", 460),
                f"{crime}: sem casos suficientes no recorte")
    r = r.iloc[::-1]
    cores = [SOBE if q >= 1.15 else _neutro(tema) for q in r[col]]
    fig = go.Figure(go.Bar(
        x=r[col], y=[_rotulo_bairro(x) for _, x in r.iterrows()], orientation="h",
        marker=dict(color=cores, cornerradius=4),
        text=[f"{br(q, 1)}× · {br(v)} reg." for q, v in zip(r[col], r[crime])], textposition="outside",
        textfont=dict(color=t["ink2"], size=11), cliponaxis=False, customdata=r["bairro"],
        hovertemplate="%{y}<br>%{x:.2f}× a média da cidade<br><i>clique para filtrar este bairro</i><extra></extra>"))
    fig.update_layout(dragmode=False)
    fig.add_vline(x=1, line=dict(color=t["ink2"], width=1, dash="dot"),
                  annotation=dict(text="média da cidade", font=dict(color=t["muted"], size=10), yanchor="bottom"))
    fig.update_xaxes(title=f"{crime}: quantas vezes acima da média da cidade (quociente locacional)",
                     range=[0, float(r[col].max()) * 1.22])
    _layout(fig, tema, "", 460)
    top = r.iloc[-1]
    acima = int((res[col] >= 1.15).sum())
    nome = CURTO.get(crime, crime)
    if top[col] >= 1.15:
        manchete = (f"{nome}: {_rotulo_bairro(top)} está {br(top[col], 1)}× acima da média da cidade · "
                    f"{acima} território{'s' if acima != 1 else ''} acima da média")
    elif top[col] >= 0.95:
        manchete = f"{nome}: nenhum território do recorte se destaca — todos perto da média da cidade"
    else:
        manchete = (f"{nome}: todo o recorte está abaixo da média da cidade "
                    f"(o mais alto é {_rotulo_bairro(top)}, {br(top[col], 1)}×)")
    return fig, manchete


# ------------------------------------------------------------------ adolescentes: taxa vs. média
def adolescentes_taxa(res: pd.DataFrame, cidade: pd.DataFrame, tema: str = "meely", n: int = 14):
    t = TEMAS[tema]
    pres_c = (cidade["apf"] + cidade["aaapai"] + cidade["cmp"] + cidade["cmba"]).sum()
    media = (cidade["aaapai"] + cidade["cmba"]).sum() / pres_c if pres_c else 0
    r = res.assign(adol=res["aaapai"] + res["cmba"]).sort_values("pct_adolescentes", ascending=False).head(n).iloc[::-1]
    if r.empty:
        return vazio(tema, "Nenhuma prisão registrada no recorte", 460), "Sem prisões no recorte"
    cores = [_destaque(tema) if p >= media * 1.25 else _neutro(tema) for p in r["pct_adolescentes"]]
    fig = go.Figure(go.Bar(
        x=r["pct_adolescentes"] * 100, y=[_rotulo_bairro(x) for _, x in r.iterrows()], orientation="h",
        marker=dict(color=cores, cornerradius=4),
        text=[f"{p:.0%} · {br(a)} adolesc." for p, a in zip(r["pct_adolescentes"], r["adol"])], textposition="outside",
        textfont=dict(color=t["ink2"], size=11), cliponaxis=False,
        customdata=r["bairro"],
        hovertemplate="%{y}<br>%{x:.1f}% das prisões são de adolescentes<br><i>clique para filtrar este bairro</i>"
                      "<extra></extra>"))
    fig.update_layout(dragmode=False)
    fig.add_vline(x=media * 100, line=dict(color=t["ink2"], width=1, dash="dot"),
                  annotation=dict(text=f"média da cidade {media:.0%}", font=dict(color=t["muted"], size=10)))
    fig.update_xaxes(title="% das prisões e apreensões que são de adolescentes (12 meses, ISP)", ticksuffix="%",
                     range=[0, float(r["pct_adolescentes"].max()) * 100 * 1.35])
    _layout(fig, tema, "", 460)
    top = r.iloc[-1]
    acima = int((res["pct_adolescentes"] >= media * 1.25).sum())
    manchete = (f"{_rotulo_bairro(top)}: {top['pct_adolescentes']:.0%} das prisões são de adolescentes — "
                f"{br(top['pct_adolescentes'] / media, 1)}× a média · {acima} territórios prioritários para o programa jovem")
    return fig, manchete


# ------------------------------------------------------------------ perfil -> programa (existente x proposta)
def sankey_status(f: pd.DataFrame, tema: str = "meely"):
    t = TEMAS[tema]
    if f.empty:
        return (vazio(tema, "Nenhum caso com esses filtros", 500),
                "Nenhum caso com esses filtros. Remova um filtro para ver dados")
    g = f.groupby(["perfil", "programa_principal"]).size().reset_index(name="n")
    perfis = list(g.groupby("perfil")["n"].sum().sort_values(ascending=False).index)
    progs = sorted(g["programa_principal"].unique(), key=lambda c: (PROGRAMAS[c].status, int(c[1:])))
    labels = perfis + [f"{PROGRAMAS[c].nome} ({'existe' if PROGRAMAS[c].status == 'Existente' else 'PROPOSTA'})"
                       for c in progs]
    idx = {p: i for i, p in enumerate(perfis)} | {c: len(perfis) + i for i, c in enumerate(progs)}
    cor_st = {"Existente": "#1fa896", "Proposta": "#d95926"}
    nos = [t["muted"]] * len(perfis) + [cor_st[PROGRAMAS[c].status] for c in progs]
    links = [("rgba(31,168,150,0.30)" if PROGRAMAS[c].status == "Existente" else "rgba(217,89,38,0.35)")
             for c in g["programa_principal"]]
    fig = go.Figure(go.Sankey(
        arrangement="snap", node=dict(label=labels, color=nos, pad=12, thickness=12, line=dict(width=0)),
        link=dict(source=g["perfil"].map(idx), target=g["programa_principal"].map(idx), value=g["n"], color=links,
                  hovertemplate="%{source.label} → %{target.label}<br>%{value} pessoas<extra></extra>")))
    fig.update_traces(textfont=dict(color=t["ink"], size=11))
    _layout(fig, tema, "", 500)
    prop = f["programa_principal"].map(lambda c: PROGRAMAS[c].status == "Proposta").mean()
    maior = f[f["programa_principal"].map(lambda c: PROGRAMAS[c].status == "Proposta")]["programa_principal"]
    nome = PROGRAMAS[maior.mode()[0]].nome if len(maior) else "—"
    manchete = (f"{prop:.0%} dos casos dependem de programas que ainda não existem — "
                f"o maior vazio é {nome}")
    return fig, manchete


INV_CURTO = {v: k for k, v in CURTO.items()}


def pulso_manchete(isp: pd.DataFrame, bairros: list[str] | None) -> str:
    d = isp if not bairros else isp[isp["bairro"].isin(bairros)]
    m = d.groupby("data")[list(CRIMES.values())].sum().sum(axis=1).tail(12)
    if len(m) < 2:
        return "Sem meses suficientes no recorte."
    MESES = ["janeiro", "fevereiro", "março", "abril", "maio", "junho", "julho", "agosto", "setembro", "outubro",
             "novembro", "dezembro"]
    ult, media = m.iloc[-1], m.mean()
    dif = (ult - media) / media
    pico = m.idxmax()
    rel = "acima" if dif > 0.02 else "abaixo" if dif < -0.02 else "na"
    txt = (f"Em {MESES[m.index[-1].month - 1]} foram {br(ult)} registros, "
           + (f"{abs(dif):.0%} {rel} da média do ano" if rel != "na" else "na média do ano") + ". ")
    txt += f"O mês mais pesado foi {MESES[pico.month - 1]} ({br(m.max())})."
    return txt


# ------------------------------------------------------------------ manchetes dos cards existentes
def manchete_faixa(f: pd.DataFrame) -> str:
    if f.empty:
        return "Nenhum caso com esses filtros. Remova um filtro para ver dados"
    adol = f[f["idade"] < 18]
    if len(adol) >= 20:
        patr = adol["crime"].isin(["Roubo", "Furto"]).mean()
        return (f"Adolescentes: {patr:.0%} dos atos são roubo ou furto — motivação econômica pede renda + escola, "
                f"não só punição")
    c = f["crime"].value_counts()
    return f"{c.index[0]} lidera o recorte com {c.iloc[0] / len(f):.0%} dos casos"


def manchete_volume(f: pd.DataFrame) -> str:
    if f.empty:
        return "Nenhum caso com esses filtros. Remova um filtro para ver dados"
    g = (f.assign(renda_b=pd.cut(f["renda_familiar_pc"], [0, 400, 800, 1600, 1e9],
                                 labels=["até R$ 400", "R$ 400–800", "R$ 800–1.600", "acima de R$ 1.600"]))
         .groupby(["faixa_etaria", "renda_b", "crime"], observed=True).agg(n=("id", "size"), risco=("risco", "mean")))
    fx, rb, cr = (g["n"] * g["risco"]).idxmax()
    return f"Núcleo crítico: {cr.lower()} entre {fx.split(' (')[0]} anos com renda per capita {rb}"


def manchete_cubo(f: pd.DataFrame) -> str:
    g = f.groupby(["faixa_etaria", "crime", "zona"]).agg(n=("id", "size"), risco=("risco", "mean"))
    if g.empty:
        return "Nenhum caso com esses filtros. Remova um filtro para ver dados"
    fx, cr, z = g["n"].idxmax()
    g10 = g[g["n"] >= 10]
    fx2, cr2, z2 = g10["risco"].idxmax() if len(g10) else (fx, cr, z)
    return (f"Maior volume: {cr.lower()} · {fx.split(' (')[0]} · {z}. Maior risco: {cr2.lower()} · "
            f"{fx2.split(' (')[0]} · {z2}")


# ------------------------------------------------------------------ simulador narrativo
def alocar(sim: pd.DataFrame, orcamento: float) -> pd.DataFrame:
    """Financia programas em ordem de retorno até esgotar o orçamento (último pode ser parcial)."""
    s = sim.sort_values("retorno_por_real", ascending=False).copy()
    resto, frac = orcamento, []
    for c in s["custo_anual"]:
        f = min(1.0, max(0.0, resto / c)) if c else 1.0
        frac.append(f)
        resto -= c * f
    s["fracao"] = frac
    for col in ("pessoas", "custo_anual", "reincidencias_evitadas", "custo_prisional_evitado"):
        s[f"{col}_fin"] = s[col] * s["fracao"]
    s["meses_equilibrio"] = s["custo_anual"] / (s["reincidencias_evitadas"].replace(0, np.nan) * config.CUSTO_PRESO_MES)
    return s


def historia(s: pd.DataFrame) -> dict:
    inv = s["custo_anual_fin"].sum()
    eco = s["custo_prisional_evitado_fin"].sum()
    return {"investimento": inv, "pessoas": s["pessoas_fin"].sum(), "evitadas": s["reincidencias_evitadas_fin"].sum(),
            "economia": eco, "saldo": eco - inv,
            "pct_potencial": s["reincidencias_evitadas_fin"].sum() / max(s["reincidencias_evitadas"].sum(), 1e-9)}


def retorno_por_real(s: pd.DataFrame, tema: str = "meely"):
    t = TEMAS[tema]
    d = s.sort_values("retorno_por_real")
    fin = d["fracao"] > 0.999
    parcial = (d["fracao"] > 0) & ~fin
    cores = [_destaque(tema) if r >= 1 else "#d95926" for r in d["retorno_por_real"]]
    opac = [1.0 if f > 0 else 0.35 for f in d["fracao"]]
    marca = ["✓ financiado" if a else ("◐ parcial" if b else "fora do orçamento") for a, b in zip(fin, parcial)]
    fig = go.Figure(go.Bar(
        x=d["retorno_por_real"], y=[f"{c} · {p}" for c, p in zip(d["codigo"], d["programa"])], orientation="h",
        marker=dict(color=cores, opacity=opac, cornerradius=4),
        text=[f"R$ {br(r, 2)} · {m}" for r, m in zip(d["retorno_por_real"], marca)], textposition="outside",
        textfont=dict(color=t["ink2"], size=11), cliponaxis=False,
        customdata=np.c_[d["custo_anual"] / 1e6, d["meses_equilibrio"].fillna(0)],
        hovertemplate="%{y}<br>Volta R$ %{x:.2f} em custo prisional por R$ 1<br>Custo anual R$ %{customdata[0]:.2f} mi"
                      "<br>Empata se cada reincidência evitada poupar %{customdata[1]:.0f} meses de prisão<extra></extra>"))
    fig.add_vline(x=1, line=dict(color=t["ink"], width=1, dash="dash"), annotation_position="bottom right",
                  annotation=dict(text="equilíbrio: R$ 1 → R$ 1", font=dict(color=t["ink2"], size=10)))
    fig.update_xaxes(title="custo prisional evitado por R$ 1 investido",
                     range=[0, float(d["retorno_por_real"].max()) * 1.55])
    _layout(fig, tema, "", 460)
    return fig


def curva_orcamento(s: pd.DataFrame, orcamento: float, tema: str = "meely"):
    t = TEMAS[tema]
    d = s.sort_values("retorno_por_real", ascending=False)
    x = np.r_[0, d["custo_anual"].cumsum().to_numpy()] / 1e6
    y = np.r_[0, d["reincidencias_evitadas"].cumsum().to_numpy()]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=y, mode="lines+markers", line=dict(color=t["ink2"], width=2),
                             marker=dict(size=7, color=t["ink2"]), showlegend=False,
                             text=[""] + list(d["codigo"]), hovertemplate="+ %{text}<br>R$ %{x:.1f} mi → %{y:.0f} "
                                                                          "reincidências evitadas<extra></extra>"))
    xo = min(orcamento, x[-1])
    yo = float(np.interp(xo, x, y))
    xs = np.r_[x[x <= xo], xo]
    ys = np.r_[y[x <= xo], yo]
    fig.add_trace(go.Scatter(x=xs, y=ys, fill="tozeroy", mode="lines", line=dict(color=_destaque(tema), width=3),
                             fillcolor="rgba(46,230,197,0.15)", hoverinfo="skip", showlegend=False))
    fig.add_vline(x=xo, line=dict(color="#2ee6c5", width=1, dash="dot"))
    fig.add_annotation(x=xo, y=yo, text=f"R$ {br(xo, 1)} mi → {br(yo)} evitadas ({yo / max(y[-1], 1e-9):.0%})",
                       showarrow=True, arrowcolor="#2ee6c5", font=dict(color="#2ee6c5", size=11), ax=70, ay=-30,
                       bgcolor="rgba(11,13,13,.8)")
    fig.update_xaxes(title="investimento acumulado (R$ milhões/ano), programas em ordem de retorno",
                     range=[0, float(x[-1]) * 1.05])
    fig.update_yaxes(range=[0, float(y[-1]) * 1.1])
    fig.update_yaxes(title="reincidências evitadas")
    _layout(fig, tema, "", 460)
    return fig


def conclusao_simulador(s: pd.DataFrame, orcamento: float) -> dict:
    h = historia(s)
    pagam = s[s["retorno_por_real"] >= 1].sort_values("retorno_por_real", ascending=False)
    nao = s[s["retorno_por_real"] < 1].sort_values("retorno_por_real")
    fin = s[s["fracao"] > 0.999]["programa"].tolist()
    parc = s[(s["fracao"] > 0) & (s["fracao"] <= 0.999)]["programa"].tolist()
    achados = []
    if len(pagam):
        achados.append("Se pagam só com a economia prisional: " + ", ".join(
            f"{p} (R$ {br(r, 2)} por R$ 1)" for p, r in zip(pagam["programa"], pagam["retorno_por_real"])) + ".")
    if len(nao):
        x = nao.iloc[0]
        achados.append(f"{x['programa']} devolve só R$ {br(x['retorno_por_real'], 2)} por R$ 1: empataria se cada "
                       f"reincidência evitada poupasse {x['meses_equilibrio']:.0f} meses de prisão — o ganho dele é "
                       f"social (emprego, renda), não fiscal.")
    alvo = (f"financia integralmente {', '.join(fin)}" + (f" e parte de {parc[0]}" if parc else "")) if fin         else (f"cobre {s[s['fracao'] > 0]['fracao'].iloc[0]:.0%} de {parc[0]}" if parc else "não cobre nenhum programa")
    achados.append(f"Com R$ {br(orcamento, 1)} mi: {alvo}" +
                   f" → {br(h['pessoas'])} pessoas atendidas e {br(h['evitadas'])} reincidências evitadas "
                   f"({h['pct_potencial']:.0%} do potencial do recorte).")
    # ponto de retornos decrescentes: onde a curva cai abaixo de 50% da inclinação inicial
    d = s.sort_values("retorno_por_real", ascending=False)
    incl = (d["reincidencias_evitadas"] / d["custo_anual"].replace(0, np.nan)).fillna(0).to_numpy()
    joelho = d["custo_anual"].cumsum().to_numpy()[np.argmax(incl < incl[0] * 0.5)] / 1e6 if (incl < incl[0] * 0.5).any() else None
    saldo = h["saldo"]
    concl = (f"A história: investir R$ {br(h['investimento'] / 1e6, 1)} mi evita {br(h['evitadas'])} reincidências e "
             f"R$ {br(h['economia'] / 1e6, 1)} mi em custo prisional — saldo fiscal de "
             f"{'+' if saldo >= 0 else '−'}R$ {br(abs(saldo) / 1e6, 1)} mi. "
             f"Comece por {d.iloc[0]['programa']} (maior retorno)"
             + (f"; acima de ~R$ {br(joelho, 1)} mi cada real extra evita menos da metade — ali o argumento passa a ser "
                f"social, não fiscal." if joelho else "."))
    return {"achados": achados, "conclusao": concl}
