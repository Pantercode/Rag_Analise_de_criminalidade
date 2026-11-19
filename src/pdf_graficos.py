"""Desenha no PDF os gráficos 2D do painel usando matplotlib, sem abrir o Chrome.

O Kaleido (exportador oficial do Plotly) precisa de um navegador e consome ~200 MB por
geração — inviável num servidor de 512 MB / 0,1 CPU como o plano gratuito do Render.
Este conversor lê a própria figura Plotly (barras, heatmap, linhas, linhas de referência)
e reproduz com matplotlib. Gráficos 3D e Sankey não têm versão leve: o PDF indica que
estão no painel.
"""
from __future__ import annotations

import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

TINTA, TINTA2, GRADE = "#0b0b0b", "#52514e", "#e1e0d9"


def suportado(fig) -> bool:
    return bool(fig.data) and all(t.type in ("bar", "heatmap", "scatter") for t in fig.data)


def _cor(c, i=0, padrao="#2a78d6"):
    if c is None:
        return padrao
    if isinstance(c, (list, tuple, np.ndarray)):
        return c[i] if len(c) > i and isinstance(c[i], str) else padrao
    return c if isinstance(c, str) else padrao


def _cmap(colorscale):
    try:
        cores = [c for _, c in colorscale]
        return LinearSegmentedColormap.from_list("raiz", cores)
    except Exception:
        return "Blues"


def imagem(fig, largura_px: int = 1100, altura_px: int | None = None) -> bytes | None:
    """PNG da figura (ou None se não houver versão leve)."""
    if not suportado(fig):
        return None
    altura_px = altura_px or int(fig.layout.height or 460)
    dpi = 160
    plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": GRADE, "axes.labelcolor": TINTA2,
                         "xtick.color": TINTA2, "ytick.color": TINTA2, "font.family": "DejaVu Sans"})
    f, ax = plt.subplots(figsize=(largura_px / 140, altura_px / 140), dpi=dpi)
    try:
        for tr in fig.data:
            if tr.type == "bar" and (tr.orientation or "v") == "h":
                ys, xs = list(tr.y), np.array(tr.x, dtype=float)
                pos = np.arange(len(ys))
                cores = [_cor(tr.marker.color, i) for i in range(len(ys))]
                op = tr.marker.opacity
                alfas = list(op) if isinstance(op, (list, tuple, np.ndarray)) else [op or 1.0] * len(ys)
                for i in range(len(ys)):
                    ax.barh(pos[i], xs[i], color=cores[i], alpha=float(alfas[i]), height=0.72)
                ax.set_yticks(pos, labels=[str(y) for y in ys])
                if tr.text is not None:
                    lim = max(abs(xs).max(), 1e-9)
                    for i, txt in enumerate(tr.text):
                        x = xs[i]
                        ax.text(x + (0.01 * lim if x >= 0 else -0.01 * lim), pos[i], str(txt), va="center",
                                ha="left" if x >= 0 else "right", fontsize=7.5, color=TINTA2)
            elif tr.type == "bar":
                ax.bar([str(x) for x in tr.x], tr.y, color=_cor(tr.marker.color), label=tr.name)
            elif tr.type == "heatmap":
                z = np.array(tr.z, dtype=float)
                im = ax.imshow(z, aspect="auto", cmap=_cmap(tr.colorscale), vmin=tr.zmin, vmax=tr.zmax)
                ax.set_xticks(range(len(tr.x)), labels=[str(x) for x in tr.x], rotation=30, ha="right")
                ax.set_yticks(range(len(tr.y)), labels=[str(y) for y in tr.y])
                if tr.text is not None:
                    for (i, j), txt in np.ndenumerate(np.array(tr.text, dtype=object)):
                        if txt:
                            ax.text(j, i, str(txt), ha="center", va="center", fontsize=7,
                                    color="white" if z[i, j] > np.nanmax(z) * 0.55 else TINTA)
                f.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
            elif tr.type == "scatter":
                x = list(tr.x) if tr.x is not None else []
                y = np.array(tr.y, dtype=float) if tr.y is not None else []
                if not len(x):
                    continue
                cor = _cor(tr.line.color if tr.line else None, padrao=TINTA2)
                if tr.fill == "tozeroy":
                    ax.fill_between(x, y, color=cor, alpha=0.18)
                    ax.plot(x, y, color=cor, lw=2.2)
                elif tr.mode and "lines" in tr.mode:
                    ax.plot(x, y, color=cor, lw=1.6, marker="o" if "markers" in tr.mode else None, ms=3.5)
                else:
                    ax.scatter(x, y, color=cor, s=14)
        # linhas de referência (add_vline / add_hline) e suas anotações
        for sh in fig.layout.shapes or []:
            estilo = dict(color=_cor(sh.line.color if sh.line else None, padrao=TINTA2), lw=1,
                          ls="--" if (sh.line and sh.line.dash) else "-")
            if sh.x0 is not None and sh.x0 == sh.x1 and str(sh.yref or "").endswith("domain"):
                ax.axvline(sh.x0, **estilo)
            elif sh.y0 is not None and sh.y0 == sh.y1 and str(sh.xref or "").endswith("domain"):
                ax.axhline(sh.y0, **estilo)
        for an in fig.layout.annotations or []:
            if an.text and an.xref not in ("paper",) and an.x is not None:
                ax.annotate(an.text.replace("<br>", " "), (an.x, ax.get_ylim()[1]), fontsize=7, color=TINTA2,
                            xytext=(3, -10), textcoords="offset points")
        xa, ya = fig.layout.xaxis, fig.layout.yaxis
        if xa.title and xa.title.text:
            ax.set_xlabel(xa.title.text)
        if ya.title and ya.title.text:
            ax.set_ylabel(ya.title.text)
        if xa.range:
            ax.set_xlim(*xa.range)
        if ya.range:
            ax.set_ylim(*ya.range)
        if ya.autorange == "reversed" and not any(t.type == "heatmap" for t in fig.data):
            ax.invert_yaxis()
        for lado in ("top", "right"):
            ax.spines[lado].set_visible(False)
        ax.grid(axis="x", color=GRADE, lw=0.6)
        ax.set_axisbelow(True)
        f.tight_layout()
        buf = io.BytesIO()
        f.savefig(buf, format="png", dpi=dpi, facecolor="white")
        return buf.getvalue()
    finally:
        plt.close(f)
