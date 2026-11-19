"""Gráficos Plotly. Cada função recebe dados já filtrados e um tema ("dark" no
painel, "light" no PDF) e devolve uma go.Figure.

Destaques:
* cubo_volume  -> go.Volume (igual ao exemplo do fórum Plotly): densidade de casos
  no espaço Idade x Passagens x Gravidade; as cascas internas mostram o "núcleo"
  onde o crime se concentra.
* cubo_risco   -> cubo externo translúcido com cubos internos (como o 2º print):
  cada cubo é uma combinação Faixa etária x Crime x Zona; tamanho = nº de casos,
  cor = risco médio de reincidência.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.ndimage import gaussian_filter

from src.classifier import PROGRAMAS
from src.isp_loader import CRIMES
from src.synthetic import FAIXAS

TEMAS = {
    "dark": dict(surface="#1a1a19", page="#0d0d0d", ink="#f0efec", ink2="#c3c2b7", muted="#898781",
                 grid="#2c2c2a", axis="#383835", mid="#383835",
                 series=["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#0ca30c", "#9085e9", "#e66767"]),
    "light": dict(surface="#fcfcfb", page="#f9f9f7", ink="#0b0b0b", ink2="#52514e", muted="#898781",
                  grid="#e1e0d9", axis="#c3c2b7", mid="#f0efec",
                  series=["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]),
    # Tema do painel (inspirado no layout Meely): quase-preto + verde-água. Paleta validada
    # (lightness/chroma/CVD/contraste) contra a superfície #0f1212.
    "meely": dict(surface="rgba(0,0,0,0)", page="#0b0d0d", ink="#e6f0ee", ink2="#9fb3af", muted="#5f706c",
                  grid="#1c2422", axis="#26302d", mid="#1f2826",
                  series=["#1fa896", "#d95926", "#9085e9", "#c98500", "#d55181", "#3987e5", "#e66767", "#0ca30c"]),
}
TEAL_DARK = ["#0c2b28", "#0f4a43", "#13695f", "#1a8a7b", "#1fa896", "#4fd1bd", "#9ef0e1"]
ACCENT = "#2ee6c5"
SEQ =["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
RED = ["#fbe0de", "#f2a9a5", "#e66767", "#c43b3b", "#8f2424"]
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'
ZONAS = ["Centro", "Zona Sul", "Zona Norte", "Zona Oeste"]
CRIMES_IND = ["Roubo", "Furto", "Tráfico de drogas", "Posse de drogas", "Homicídio (CVLI)",
              "Lesão corporal", "Estelionato", "Ameaça"]


def seq_scale(tema: str) -> list:
    # mesmo ramo azul; no fundo escuro a ordem inverte para "mais intenso = mais visível"
    steps = {"light": SEQ, "meely": TEAL_DARK}.get(
        tema, ["#104281", "#1c5cab", "#2a78d6", "#5598e7", "#86b6ef", "#b7d3f6", "#e8f1fd"])
    return [[i / (len(steps) - 1), c] for i, c in enumerate(steps)]


def br(n: float, dec: int = 0) -> str:
    s = f"{n:,.{dec}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def _layout(fig: go.Figure, tema: str, titulo: str = "", altura: int = 460) -> go.Figure:
    t = TEMAS[tema]
    fig.update_layout(
        title=dict(text=titulo, font=dict(size=15, color=t["ink"]), x=0.01, xanchor="left"),
        paper_bgcolor=t["surface"], plot_bgcolor=t["surface"], height=altura,
        font=dict(family=FONT, color=t["ink2"], size=12), margin=dict(l=10, r=10, t=50 if titulo else 10, b=10),
        hoverlabel=dict(bgcolor=t["page"], font=dict(color=t["ink"], family=FONT), bordercolor=t["axis"]),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=t["ink2"])),
    )
    fig.update_xaxes(gridcolor=t["grid"], linecolor=t["axis"], zeroline=False, tickfont=dict(color=t["muted"]))
    fig.update_yaxes(gridcolor=t["grid"], linecolor=t["axis"], zeroline=False, tickfont=dict(color=t["muted"]))
    return fig


def vazio(tema: str = "meely", msg: str = "Nenhum caso com esses filtros", altura: int = 300) -> go.Figure:
    """Gráfico sem dados: fundo do tema, sem eixos, com a explicação no centro."""
    t = TEMAS[tema]
    fig = go.Figure()
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=altura,
                      margin=dict(l=10, r=10, t=10, b=10), xaxis=dict(visible=False), yaxis=dict(visible=False),
                      annotations=[dict(text=msg, showarrow=False, x=0.5, y=0.5, xref="paper", yref="paper",
                                        font=dict(color=t["muted"], size=12, family=FONT))])
    return fig


def _scene(t: dict, xt: str, yt: str, zt: str, **eixos) -> dict:
    ax = lambda title: dict(title=dict(text=title, font=dict(color=t["ink2"])), backgroundcolor=t["surface"],
                            gridcolor=t["grid"], showbackground=True, zerolinecolor=t["axis"],
                            tickfont=dict(color=t["muted"], size=10))
    sc = dict(xaxis=ax(xt), yaxis=ax(yt), zaxis=ax(zt), bgcolor=t["surface"],
              camera=dict(eye=dict(x=1.6, y=-1.6, z=1.1)), aspectmode="cube")
    for k, v in eixos.items():
        sc[k].update(v)
    return sc


# ---------------------------------------------------------------- 3D: volume
def cubo_volume(f: pd.DataFrame, tema: str = "dark") -> go.Figure:
    t = TEMAS[tema]
    if f.empty:
        return vazio(tema, "Nenhum caso com esses filtros. Remova um filtro para ver dados.", 560)
    # Premissa de cor: ÍNDICE DE PRESSÃO = concentração de casos × risco médio de reincidência.
    # Núcleo amarelo = onde se acumulam muitos casos de alto risco; bordas roxas = baixa pressão.
    # Eixos: Idade × Renda familiar per capita (log) × Gravidade — os três têm o "miolo" no
    # interior do cubo, o que forma as cascas aninhadas (núcleo quente no centro).
    bins = (16, 13, 13)
    rng = [(10, 62), (2.0, 3.7), (0, 12)]
    dados = np.column_stack([f["idade"], np.log10(f["renda_familiar_pc"].clip(100, 5000)), f["gravidade"]]).astype(float)
    H, edges = np.histogramdd(dados, bins=bins, range=rng)
    R, _ = np.histogramdd(dados, bins=bins, range=rng, weights=f["risco"].to_numpy(float))
    Hs, Rs = gaussian_filter(H, sigma=1.8), gaussian_filter(R, sigma=1.8)
    risco_medio = np.divide(Rs, Hs, out=np.zeros_like(Rs), where=Hs > 1e-6)
    P = (Hs / Hs.max() if Hs.max() > 0 else Hs) * risco_medio
    P = P / P.max() * 100 if P.max() > 0 else P
    centers = [(e[:-1] + e[1:]) / 2 for e in edges]
    X, Y, Z = np.meshgrid(*centers, indexing="ij")
    fig = go.Figure(go.Volume(
        x=X.ravel().round(2), y=Y.ravel().round(3), z=Z.ravel().round(2), value=P.ravel().round(1),
        isomin=4, isomax=100, opacity=0.22, surface_count=12, colorscale="Plasma",
        caps=dict(x_show=True, y_show=True, z_show=True),
        colorbar=dict(title=dict(text="Pressão<br>casos × risco", font=dict(color=t["ink2"])),
                      tickvals=[10, 50, 90], ticktext=["baixa", "média", "crítica"],
                      tickfont=dict(color=t["muted"]), thickness=12, len=0.6),
        customdata=np.round(10 ** Y.ravel(), -1),
        hovertemplate="Idade %{x:.0f} anos<br>Renda pc R$ %{customdata:,.0f}<br>Gravidade %{z:.1f}"
                      "<br>Pressão %{value:.0f}/100<extra></extra>",
    ))
    # contorno do cubo (moldura), como no exemplo de referência
    fig.add_trace(_moldura(rng, t))
    rendas = [100, 300, 1000, 3000]
    fig.update_layout(scene=_scene(t, "Idade", "Renda familiar pc (R$)", "Gravidade do crime",
                                   yaxis=dict(tickvals=list(np.log10(rendas)), ticktext=[br(r) for r in rendas])))
    return _layout(fig, tema, "", 560)


def _moldura(rng, t) -> go.Scatter3d:
    (x0, x1), (y0, y1), (z0, z1) = rng
    xs, ys, zs = [], [], []
    for a, b in [((x0, y0, z0), (x1, y0, z0)), ((x1, y0, z0), (x1, y1, z0)), ((x1, y1, z0), (x0, y1, z0)),
                 ((x0, y1, z0), (x0, y0, z0)), ((x0, y0, z1), (x1, y0, z1)), ((x1, y0, z1), (x1, y1, z1)),
                 ((x1, y1, z1), (x0, y1, z1)), ((x0, y1, z1), (x0, y0, z1)), ((x0, y0, z0), (x0, y0, z1)),
                 ((x1, y0, z0), (x1, y0, z1)), ((x1, y1, z0), (x1, y1, z1)), ((x0, y1, z0), (x0, y1, z1))]:
        xs += [a[0], b[0], None]; ys += [a[1], b[1], None]; zs += [a[2], b[2], None]
    return go.Scatter3d(x=xs, y=ys, z=zs, mode="lines", line=dict(color=t["muted"], width=2),
                        hoverinfo="skip", showlegend=False)


# ---------------------------------------------------------------- 3D: cubos
def _cubo(cx, cy, cz, s):
    h = s / 2
    v = np.array([[cx - h, cy - h, cz - h], [cx + h, cy - h, cz - h], [cx + h, cy + h, cz - h], [cx - h, cy + h, cz - h],
                  [cx - h, cy - h, cz + h], [cx + h, cy - h, cz + h], [cx + h, cy + h, cz + h], [cx - h, cy + h, cz + h]])
    i = [0, 0, 4, 4, 0, 0, 1, 1, 2, 2, 3, 3]
    j = [1, 2, 5, 6, 1, 5, 2, 6, 3, 7, 0, 4]
    k = [2, 3, 6, 7, 5, 4, 6, 5, 7, 6, 4, 7]
    return v, i, j, k


def cubo_risco(f: pd.DataFrame, tema: str = "dark") -> go.Figure:
    t = TEMAS[tema]
    if f.empty:
        return vazio(tema, "Nenhum caso com esses filtros. Remova um filtro para ver dados.", 560)
    g = (f.groupby(["faixa_etaria", "crime", "zona"]).agg(casos=("id", "size"), risco=("risco", "mean"),
                                                         passagens=("passagens", "mean")).reset_index())
    g = g[g["casos"] >= 3]
    fig = go.Figure()
    # cubo externo (universo de análise) translúcido
    v, i, j, k = _cubo((len(FAIXAS) - 1) / 2, (len(CRIMES_IND) - 1) / 2, (len(ZONAS) - 1) / 2, 1)
    v = v * [len(FAIXAS), len(CRIMES_IND), len(ZONAS)] + [0, 0, 0]
    v = v - v.min(axis=0) - 0.5
    fig.add_trace(go.Mesh3d(x=v[:, 0], y=v[:, 1], z=v[:, 2], i=i, j=j, k=k, color=ACCENT if tema == "meely" else "#86b6ef",
                            opacity=0.05, hoverinfo="skip", showscale=False))
    if not g.empty:
        smax = g["casos"].max()
        X, Y, Z, I, J, K, inten = [], [], [], [], [], [], []
        for n, r in enumerate(g.itertuples()):
            s = 0.25 + 0.65 * np.sqrt(r.casos / smax)
            vv, ii, jj, kk = _cubo(FAIXAS.index(r.faixa_etaria), CRIMES_IND.index(r.crime), ZONAS.index(r.zona), s)
            off = n * 8
            X += list(vv[:, 0]); Y += list(vv[:, 1]); Z += list(vv[:, 2])
            I += [a + off for a in ii]; J += [a + off for a in jj]; K += [a + off for a in kk]
            inten += [r.risco] * 8
        fig.add_trace(go.Mesh3d(x=X, y=Y, z=Z, i=I, j=J, k=K, intensity=inten, intensitymode="vertex",
                                colorscale=[[0, "#f2a9a5"], [0.5, "#e66767"], [1, "#8f2424"]],
                                cmin=20, cmax=60, opacity=0.85, flatshading=True, hoverinfo="skip",
                                colorbar=dict(title=dict(text="Risco médio<br>reincidência", font=dict(color=t["ink2"])),
                                              tickfont=dict(color=t["muted"]), thickness=12, len=0.6)))
        fig.add_trace(go.Scatter3d(
            x=[FAIXAS.index(a) for a in g["faixa_etaria"]], y=[CRIMES_IND.index(c) for c in g["crime"]],
            z=[ZONAS.index(z) for z in g["zona"]], mode="markers", marker=dict(size=14, opacity=0),
            customdata=g[["faixa_etaria", "crime", "zona", "casos", "risco", "passagens"]].to_numpy(),
            hovertemplate="<b>%{customdata[1]}</b> · %{customdata[0]}<br>%{customdata[2]}<br>"
                          "%{customdata[3]} casos · risco médio %{customdata[4]:.0f}<br>"
                          "%{customdata[5]:.1f} passagens em média<extra></extra>", showlegend=False))
    eixo = lambda vals: dict(tickvals=list(range(len(vals))), ticktext=[x.split(" (")[0] for x in vals])
    fig.update_layout(scene=_scene(t, "Faixa etária", "Crime", "Zona",
                                   xaxis=eixo(FAIXAS), yaxis=eixo(CRIMES_IND), zaxis=eixo(ZONAS)))
    return _layout(fig, tema, "", 560)


# ---------------------------------------------------------------- 2D
def heatmap_faixa_crime(f: pd.DataFrame, tema: str = "dark") -> go.Figure:
    t = TEMAS[tema]
    tab = pd.crosstab(f["faixa_etaria"], f["crime"]).reindex(index=FAIXAS, columns=CRIMES_IND, fill_value=0)
    pct = tab.div(tab.sum(axis=1).replace(0, np.nan), axis=0).fillna(0) * 100
    fig = go.Figure(go.Heatmap(
        z=pct.values, x=CRIMES_IND, y=[x.split(" (")[0] for x in FAIXAS], customdata=tab.values,
        colorscale=seq_scale(tema), xgap=2, ygap=2,
        colorbar=dict(title=dict(text="% da faixa", font=dict(color=t["ink2"])), tickfont=dict(color=t["muted"]), thickness=12),
        hovertemplate="%{y} anos · %{x}<br>%{z:.1f}% da faixa (%{customdata} casos)"
                      "<br><i>clique para filtrar esta idade e crime</i><extra></extra>",
        text=np.where(pct.values >= 15, np.round(pct.values).astype(int).astype(str) + "%", ""),
        texttemplate="%{text}", textfont=dict(size=11)))
    fig.update_yaxes(autorange="reversed", title="Faixa etária")
    return _layout(fig, tema, "", 380)


def heatmap_ql_bairros(resumo: pd.DataFrame, tema: str = "dark", top: int = 41) -> go.Figure:
    """Bairro x Crime pelo quociente locacional (dados REAIS ISP). Divergente em torno de 1."""
    t = TEMAS[tema]
    crimes = list(CRIMES)
    r = resumo.sort_values("total_ocorrencias", ascending=False).head(top)
    ql = r[[f"QL_{c}" for c in crimes]].astype(float)
    z = np.log2(ql.clip(lower=0.125, upper=8)).to_numpy()
    fria = ("#13695f", "#1fa896") if tema == "meely" else ("#184f95", "#6da7ec")
    escala = [[0, fria[0]], [0.25, fria[1]], [0.5, t["mid"]], [0.75, "#e66767"], [1, "#8f2424"]]
    fig = go.Figure(go.Heatmap(
        z=z, x=crimes, y=r["bairro"], zmin=-2, zmax=2, colorscale=escala, xgap=2, ygap=2,
        customdata=np.dstack([ql.to_numpy(), r[crimes].to_numpy()]),
        colorbar=dict(title=dict(text="vs. média<br>da cidade", font=dict(color=t["ink2"])),
                      tickvals=[-2, -1, 0, 1, 2], ticktext=["¼×", "½×", "1×", "2×", "4×"],
                      tickfont=dict(color=t["muted"]), thickness=12),
        hovertemplate="<b>%{y}</b> · %{x}<br>%{customdata[0]:.2f}× a média da cidade<br>"
                      "%{customdata[1]:,.0f} registros (12 meses)<extra></extra>"))
    fig.update_yaxes(autorange="reversed", tickfont=dict(size=10))
    return _layout(fig, tema, "", max(420, 18 * len(r) + 80))


def tendencia(isp: pd.DataFrame, crimes: list[str], bairros: list[str] | None, tema: str = "dark") -> go.Figure:
    t = TEMAS[tema]
    d = isp if not bairros else isp[isp["bairro"].isin(bairros)]
    d = d[d["data"] >= d["data"].max() - pd.DateOffset(months=35)]
    m = d.groupby("data")[[CRIMES[c] for c in crimes]].sum()
    fig = go.Figure()
    for n, c in enumerate(crimes[:8]):
        cor = t["series"][list(CRIMES).index(c) % 8]
        fig.add_trace(go.Scatter(x=m.index, y=m[CRIMES[c]], name=c, mode="lines",
                                 line=dict(color=cor, width=2),
                                 hovertemplate=f"{c}: %{{y:,.0f}}<extra></extra>"))
    fig.update_layout(hovermode="x unified", legend=dict(orientation="h", y=-0.15))
    return _layout(fig, tema, "", 380)


def barras_adolescentes(resumo: pd.DataFrame, tema: str = "dark", top: int = 15) -> go.Figure:
    t = TEMAS[tema]
    r = resumo.assign(adol=resumo["aaapai"] + resumo["cmba"]).sort_values("adol", ascending=False).head(top)[::-1]
    fig = go.Figure(go.Bar(
        x=r["adol"], y=r["bairro"], orientation="h", marker=dict(color=t["series"][0], cornerradius=4),
        customdata=r["pct_adolescentes"] * 100,
        text=[f"{br(a)} · {p:.0f}%" for a, p in zip(r["adol"], r["pct_adolescentes"] * 100)],
        textposition="outside", textfont=dict(color=t["ink2"], size=11), cliponaxis=False,
        hovertemplate="<b>%{y}</b><br>%{x} adolescentes apreendidos<br>%{customdata:.1f}% de todas as prisões<extra></extra>"))
    fig.update_xaxes(title="Adolescentes apreendidos (12 meses, ISP)")
    return _layout(fig, tema, "", 460)


def sankey_perfil_programa(f: pd.DataFrame, tema: str = "dark") -> go.Figure:
    t = TEMAS[tema]
    g = f.groupby(["perfil", "programa_principal"]).size().reset_index(name="n")
    perfis = sorted(g["perfil"].unique())
    progs = sorted(g["programa_principal"].unique(), key=lambda c: int(c[1:]))
    labels = perfis + [f"{c} · {PROGRAMAS[c].nome}" for c in progs]
    idx = {p: i for i, p in enumerate(perfis)} | {c: len(perfis) + i for i, c in enumerate(progs)}
    cores_nos = [t["muted"]] * len(perfis) + [t["series"][0]] * len(progs)
    fig = go.Figure(go.Sankey(
        arrangement="snap",
        node=dict(label=labels, color=cores_nos, pad=14, thickness=14, line=dict(color=t["surface"], width=2)),
        link=dict(source=g["perfil"].map(idx), target=g["programa_principal"].map(idx), value=g["n"],
                  color={"meely": "rgba(31,168,150,0.28)", "dark": "rgba(57,135,229,0.25)"}.get(tema, "rgba(42,120,214,0.22)"),
                  hovertemplate="%{source.label} → %{target.label}<br>%{value} pessoas<extra></extra>")))
    fig.update_traces(textfont=dict(color=t["ink"], size=11))
    return _layout(fig, tema, "", 520)


def barras_impacto(sim: pd.DataFrame, tema: str = "dark") -> go.Figure:
    t = TEMAS[tema]
    s = sim.sort_values("custo_prisional_evitado")
    nomes = [f"{c} · {p}" for c, p in zip(s["codigo"], s["programa"])]
    fig = go.Figure([
        go.Bar(y=nomes, x=s["custo_anual"] / 1e6, name="Custo anual do programa", orientation="h",
               marker=dict(color=t["series"][0], cornerradius=4),
               hovertemplate="%{y}<br>Custo: R$ %{x:.2f} mi/ano<extra></extra>"),
        go.Bar(y=nomes, x=s["custo_prisional_evitado"] / 1e6, name="Custo prisional evitado", orientation="h",
               marker=dict(color=t["series"][1], cornerradius=4),
               hovertemplate="%{y}<br>Evitado: R$ %{x:.2f} mi<extra></extra>"),
    ])
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.08, legend=dict(orientation="h", y=-0.12))
    fig.update_xaxes(title="R$ milhões")
    return _layout(fig, tema, "", 460)


# ---------------------------------------------------------------- hero / uso
def nuvem_casos(f: pd.DataFrame, tema: str = "meely", max_pts: int = 900,
                dica: str = "clique para ver casos parecidos (mesmo bairro e crime)",
                vazio_msg: str = "Nenhum caso com esses filtros") -> go.Figure:
    """Nuvem de partículas (card principal): cada ponto é um caso no espaço Idade x
    Passagens x Gravidade, com filamentos saindo do núcleo (caso mediano) até os casos
    de risco alto — a "explosão" mostra quem está se afastando do centro."""
    t = TEMAS[tema]
    if f.empty:
        return vazio(tema, vazio_msg, 300)
    fig = go.Figure()
    if not f.empty:
        rng = np.random.default_rng(7)
        s = f.sample(min(len(f), max_pts), random_state=7)
        x = s["idade"].to_numpy(float) + rng.normal(0, 0.6, len(s))
        y = s["passagens"].to_numpy(float) + rng.normal(0, 0.35, len(s))
        z = s["gravidade"].to_numpy(float) + rng.normal(0, 0.35, len(s))
        cx, cy, cz = np.median(x), np.median(y), np.median(z)
        alto = s["risco"].to_numpy() >= 45
        # filamentos pintados pela mesma premissa (risco): roxo -> laranja -> amarelo
        risco = s["risco"].to_numpy(float)
        lx, ly, lz, lc = [], [], [], []
        for xi, yi, zi, ri in zip(x[alto][:180], y[alto][:180], z[alto][:180], risco[alto][:180]):
            lx += [cx, xi, None]; ly += [cy, yi, None]; lz += [cz, zi, None]; lc += [ri, ri, ri]
        fig.add_trace(go.Scatter3d(x=lx, y=ly, z=lz, mode="lines", hoverinfo="skip", showlegend=False, opacity=0.35,
                                   line=dict(color=lc, colorscale="Plasma", cmin=10, cmax=70, width=1.2)))
        fig.add_trace(go.Scatter3d(
            x=x.round(2), y=y.round(2), z=z.round(2), mode="markers", showlegend=False,
            marker=dict(size=np.where(alto, 2.8, 1.8), color=s["risco"], cmin=10, cmax=70, colorscale="Plasma",
                        opacity=0.92, showscale=True,
                        colorbar=dict(title=dict(text="Risco", font=dict(color=t["muted"], size=10)), thickness=6,
                                      len=0.5, x=0.02, xanchor="left", tickvals=[15, 40, 65],
                                      ticktext=["baixo", "médio", "alto"], tickfont=dict(color=t["muted"], size=9),
                                      outlinewidth=0)),
            customdata=s[["nome", "crime", "bairro", "risco"]].to_numpy(),
            hovertemplate="%{customdata[0]}<br>%{customdata[1]} · %{customdata[2]}<br>"
                          "risco %{customdata[3]:.0f}" + (f"<br><i>{dica}</i>" if dica else "") + "<extra></extra>"))
        fig.add_trace(go.Scatter3d(x=[cx], y=[cy], z=[cz], mode="markers", hoverinfo="skip", showlegend=False,
                                   marker=dict(size=7, color="#f0f921", line=dict(color="#ffffff", width=1))))
    eixo = dict(visible=False, showbackground=False)
    fig.update_layout(scene=dict(xaxis=eixo, yaxis=eixo, zaxis=eixo, bgcolor="rgba(0,0,0,0)",
                                 camera=dict(eye=dict(x=1.5, y=0.9, z=0.5)), aspectmode="cube"),
                      paper_bgcolor="rgba(0,0,0,0)", margin=dict(l=0, r=0, t=0, b=0), height=300,
                      hoverlabel=dict(bgcolor=t["page"], font=dict(color=t["ink"], family=FONT)))
    return fig


def passo_mensal(isp: pd.DataFrame, bairros: list[str] | None, tema: str = "meely", meses: int = 12) -> go.Figure:
    """Gráfico em degraus (estilo 'Usage'): total mensal de registros, último mês destacado."""
    t = TEMAS[tema]
    d = isp if not bairros else isp[isp["bairro"].isin(bairros)]
    m = d.groupby("data")[list(CRIMES.values())].sum().sum(axis=1).tail(meses)
    MESES = ["jan", "fev", "mar", "abr", "mai", "jun", "jul", "ago", "set", "out", "nov", "dez"]
    rotulos = [f"{MESES[x.month - 1]}/{str(x.year)[2:]}" for x in m.index]
    fig = go.Figure(go.Scatter(x=m.index, y=m.values, mode="lines", line=dict(shape="hv", color=t["ink2"], width=1.5),
                               customdata=rotulos,
                               hovertemplate="%{customdata}: %{y:,.0f} registros<extra></extra>"))
    if len(m):
        fig.add_hline(y=float(m.mean()), line=dict(color=t["muted"], width=1, dash="dot"),
                      annotation=dict(text="média", font=dict(color=t["muted"], size=9), xanchor="left", x=0))
    if len(m):
        fig.add_trace(go.Scatter(x=[m.index[-1]], y=[m.values[-1]], mode="markers+text", text=[br(m.values[-1])],
                                 textposition="top center", textfont=dict(color=ACCENT, size=11),
                                 marker=dict(size=9, color=ACCENT, symbol="square"), hoverinfo="skip"))
        fig.add_vline(x=m.index[-1], line=dict(color=ACCENT, width=1, dash="dot"))
    fig.update_layout(showlegend=False)
    fig.update_xaxes(tickvals=list(m.index[::2]), ticktext=rotulos[::2], showgrid=True)
    fig.update_yaxes(showticklabels=False)
    _layout(fig, tema, "", 190)
    fig.update_layout(margin=dict(l=4, r=4, t=14, b=4))
    return fig
