"""Relatório de tratativa em PDF: cada análise = gráfico + achados + conclusão,
fechando com plano de ação por território e catálogo de programas."""
from __future__ import annotations

import io
from datetime import datetime

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

import config
from src import charts, conclusions, diagnostico, insights, pdf_graficos, recomendacao
from src.classifier import PROGRAMAS, simular_impacto
from src.rag import METODOLOGIA

AZUL = colors.HexColor("#1c5cab")
TINTA = colors.HexColor("#0b0b0b")
TINTA2 = colors.HexColor("#52514e")
LINHA = colors.HexColor("#e1e0d9")
FUNDO = colors.HexColor("#f0efec")

ss = getSampleStyleSheet()
H1 = ParagraphStyle("h1", parent=ss["Heading1"], fontName="Helvetica-Bold", fontSize=20, textColor=TINTA, spaceAfter=6)
H2 = ParagraphStyle("h2", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=14, textColor=AZUL,
                    spaceBefore=10, spaceAfter=4)
TXT = ParagraphStyle("t", parent=ss["BodyText"], fontName="Helvetica", fontSize=9.5, leading=13, textColor=TINTA,
                     alignment=TA_LEFT)
PEQ = ParagraphStyle("p", parent=TXT, fontSize=8, leading=10.5, textColor=TINTA2)
CONC = ParagraphStyle("c", parent=TXT, fontName="Helvetica", fontSize=10, leading=14)


def _img(fig, w_cm=17.5, h_px=None):
    """Imagem do gráfico. Motor 'leve' (matplotlib, sem Chrome) para servidores pequenos;
    'plotly' (Kaleido + Chrome, fiel ao painel); 'auto' tenta o Plotly e cai para o leve."""
    h = int(h_px or fig.layout.height or 460)
    png = None
    if config.PDF_MOTOR in ("plotly", "auto"):
        try:
            png = fig.to_image(format="png", width=1100, height=h, scale=2)
        except Exception:
            png = None
    if png is None and config.PDF_MOTOR != "plotly":
        png = pdf_graficos.imagem(fig, 1100, h)
    if png is None:
        return Paragraph("<i>Gráfico 3D/interativo: veja a versão completa no painel RAIZ.</i>", PEQ)
    return Image(io.BytesIO(png), width=w_cm * cm, height=w_cm * cm * h / 1100)


def _bloco_conclusao(texto: str) -> Table:
    t = Table([[Paragraph(f"<b>Conclusão.</b> {texto}", CONC)]], colWidths=[17.5 * cm])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), FUNDO), ("LINEBEFORE", (0, 0), (0, -1), 3, AZUL),
                           ("LEFTPADDING", (0, 0), (-1, -1), 10), ("TOPPADDING", (0, 0), (-1, -1), 8),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))
    return t


def _secao(titulo: str, subtitulo: str, fig, c: dict) -> list:
    itens = [Paragraph(titulo, H2), Paragraph(subtitulo, PEQ), Spacer(1, 4)]
    if fig is not None:
        itens.append(_img(fig))
    itens += [Paragraph(f"• {a}", TXT) for a in c["achados"]]
    itens += [Spacer(1, 6), _bloco_conclusao(c["conclusao"]), Spacer(1, 10)]
    return [KeepTogether(itens[:4]), *itens[4:]]


def _tabela(dados: list[list], larguras: list[float], cab=True) -> Table:
    t = Table([[Paragraph(str(x), PEQ) for x in linha] for linha in dados], colWidths=[w * cm for w in larguras],
              repeatRows=1 if cab else 0)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), FUNDO), ("LINEBELOW", (0, 0), (-1, -1), 0.4, LINHA),
                           ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    return t


def _rodape(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(TINTA2)
    canvas.drawString(1.8 * cm, 1.1 * cm, "Dados por bairro: ISP-RJ (reais). Fichas individuais: fictícias (LGPD).")
    canvas.drawRightString(A4[0] - 1.8 * cm, 1.1 * cm, f"pág. {doc.page}")
    canvas.restoreState()


# Órgão do destinatário -> eixo do diagnóstico priorizado + foco da carta de abertura
ORGAOS = {
    "Secretaria de Educação": ("Educação", "onde ampliar escola integral, EJA e busca ativa para tirar jovens da rota do crime"),
    "Assistência Social": ("Proteção social", "quais famílias e territórios precisam de renda protetiva, CRAS/CREAS e proteção"),
    "Trabalho e Renda": ("Trabalho e renda", "onde o primeiro emprego e a qualificação têm maior potencial de reduzir crimes patrimoniais"),
    "Saúde": ("Saúde", "onde CAPS AD, redução de danos e atendimento a vítimas são mais urgentes"),
    "Urbanismo e Obras": ("Urbanismo", "onde iluminação, urbanização e ordenamento urbano atacam os pontos de maior incidência"),
    "Segurança Pública": ("Segurança e justiça", "onde concentrar dissuasão focada, mediação e combate à receptação"),
    "ONG / Sociedade civil": (None, "onde projetos sociais terão maior impacto e quais indicadores acompanhar"),
}


def _slug(t: str) -> str:
    import re
    import unicodedata
    t = "".join(c for c in unicodedata.normalize("NFD", t) if unicodedata.category(c) != "Mn")
    return re.sub(r"[^a-zA-Z0-9]+", "_", t).strip("_").lower()[:40] or "destinatario"


def gerar_pdf(estado, fichas: pd.DataFrame, filtros_txt: str = "Toda a capital",
              analise_ia: str | None = None, destino=None, destinatario: dict | None = None) -> "Path":
    """destinatario: {"nome": str, "orgao": chave de ORGAOS, "mensagem": str opcional} -> PDF personalizado."""
    dest = destinatario or {}
    eixo_foco, foco_txt = ORGAOS.get(dest.get("orgao") or "", (None, ""))
    sufixo = f"_{_slug(dest['nome'])}" if dest.get("nome") else ""
    destino = destino or config.OUT_DIR / f"tratativa{sufixo}_{datetime.now():%Y%m%d_%H%M%S}.pdf"
    resumo, isp = estado.resumo, estado.isp
    sim = simular_impacto(fichas) if not fichas.empty else pd.DataFrame()
    T = "light"
    doc = SimpleDocTemplate(str(destino), pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm,
                            topMargin=1.6 * cm, bottomMargin=1.8 * cm, title="Relatório de Tratativa — Criminalidade RJ")
    s: list = []

    # Capa / sumário executivo
    s += [Paragraph("RAIZ · Relatório de Tratativa", H1),
          Paragraph(f"Criminalidade, perfis e programas sociais · Rio de Janeiro (capital)", TXT),
          Paragraph(f"Período ISP: {estado.periodo} · Recorte: {filtros_txt} · Gerado em {datetime.now():%d/%m/%Y %H:%M}", PEQ),
          Spacer(1, 8)]
    if dest.get("nome"):
        orgao = dest.get("orgao") or ""
        carta = (f"Prezado(a) {dest['nome']},<br/><br/>"
                 f"este relatório foi preparado para {orgao or 'você'} com recorte em <b>{filtros_txt}</b>. "
                 + (f"O foco é mostrar {foco_txt}. " if foco_txt else "")
                 + "Cada análise traz os números reais do ISP-RJ, o que eles significam e uma conclusão acionável; "
                 + (f"as ações do eixo <b>{eixo_foco}</b> aparecem destacadas no diagnóstico por território." if eixo_foco
                    else "o diagnóstico por território reúne as ações de todos os eixos."))
        if dest.get("mensagem"):
            carta += f"<br/><br/><i>{dest['mensagem']}</i>"
        ct = Table([[Paragraph(f"<font size=8 color='#52514e'>PREPARADO PARA</font><br/><b>{dest['nome']}</b>"
                               f"{' · ' + orgao if orgao else ''}", CONC)], [Paragraph(carta, TXT)]],
                   colWidths=[17.5 * cm])
        ct.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), FUNDO), ("BOX", (0, 0), (-1, -1), 0.5, LINHA),
                                ("LINEBEFORE", (0, 0), (0, -1), 3, AZUL), ("LEFTPADDING", (0, 0), (-1, -1), 10),
                                ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))
        s += [ct, Spacer(1, 10)]
    adol = int((fichas["idade"] < 18).sum()) if not fichas.empty else 0
    kpis = [["Fichas analisadas", "Adolescentes", "Risco alto", "Ocorrências ISP (12m)"],
            [charts.br(len(fichas)), charts.br(adol), charts.br((fichas["nivel_risco"] == "Alto").sum()),
             charts.br(resumo["total_ocorrencias"].sum())]]
    kt = Table(kpis, colWidths=[4.375 * cm] * 4)
    kt.setStyle(TableStyle([("FONT", (0, 0), (-1, 0), "Helvetica", 8), ("TEXTCOLOR", (0, 0), (-1, 0), TINTA2),
                            ("FONT", (0, 1), (-1, 1), "Helvetica-Bold", 18), ("TEXTCOLOR", (0, 1), (-1, 1), TINTA),
                            ("BOX", (0, 0), (-1, -1), 0.5, LINHA), ("INNERGRID", (0, 0), (-1, -1), 0.5, LINHA),
                            ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))
    s += [kt, Spacer(1, 10), Paragraph("Sumário executivo", H2),
          _bloco_conclusao(conclusions.geral(fichas, resumo, sim)), Spacer(1, 6)]
    if analise_ia:
        s += [Paragraph("Análise do agente (IA)", H2)]
        s += [Paragraph(p.replace("**", ""), TXT) for p in analise_ia.split("\n") if p.strip()]
    s.append(PageBreak())

    if not fichas.empty:
        s += _secao(f"1. {insights.manchete_volume(fichas)}",
                    "Cubo de volume · pressão = casos × risco médio · Idade × Renda familiar × Gravidade · "
                    "núcleo amarelo = pressão crítica.",
                    charts.cubo_volume(fichas, T), conclusions.volume(fichas))
        s += _secao(f"2. {insights.manchete_cubo(fichas)}",
                    "Cubo de risco · faixa × crime × zona · tamanho = casos · cor = risco de reincidência.",
                    charts.cubo_risco(fichas, T), conclusions.cubo(fichas))
        s += _secao(f"3. {insights.manchete_faixa(fichas)}",
                    "Crime predominante por faixa etária (linhas somam 100%).",
                    charts.heatmap_faixa_crime(fichas, T), conclusions.faixa_crime(fichas))
    for crime_ql in ("Tráfico de drogas", "Roubo", "Homicídio (CVLI)"):
        g, m = insights.ranking_crime(resumo, crime_ql, T, n=10)
        s += _secao(f"4. {m}", "Onde o crime se concentra · quociente locacional · vermelho = acima da média (ISP real).",
                    g, conclusions.ql_bairros(resumo) if crime_ql == "Tráfico de drogas" else
                    {"achados": [], "conclusao": f"Priorize os territórios em vermelho para ações específicas de "
                                                 f"{crime_ql.lower()} (ver diagnóstico por território)."})
    g, m = insights.variacao_crimes(resumo, T)
    s += _secao(f"5. {m}", "O que sobe e o que cai · últimos 12 meses vs. 12 anteriores (ISP real).",
                g, conclusions.tendencia(isp, resumo))
    g, m = insights.adolescentes_taxa(resumo, estado.resumo, T)
    s += _secao(f"6. {m}", "% das prisões que são de adolescentes · linha = média da cidade (ISP real).",
                g, conclusions.adolescentes(resumo))
    if not fichas.empty:
        g, m = insights.sankey_status(fichas, T)
        s += _secao(f"7. {m}", "Do perfil ao programa · verde = existe · laranja = proposto.", g, conclusions.sankey(fichas))
        orc = 3.0
        al = insights.alocar(sim, orc * 1e6)
        c = insights.conclusao_simulador(al, orc)
        s += _secao(f"8. Simulador: com R$ {charts.br(orc, 1)} mi, o que financiar primeiro",
                    f"Premissas: custódia R$ {charts.br(config.CUSTO_PRESO_MES)}/mês, pena média "
                    f"{config.MESES_PENA_MEDIA:.0f} meses, reincidência base 42%.",
                    insights.retorno_por_real(al, T), c)
        s.append(_img(insights.curva_orcamento(al, orc, T)))

    # Recomendação final
    rec = recomendacao.gerar(fichas, resumo if len(resumo) else estado.resumo, estado.resumo, estado.fichas, 3.0, filtros_txt)
    if rec:
        s += [PageBreak(), Paragraph("Recomendação final", H1), _bloco_conclusao(rec["titulo"]), Spacer(1, 8)]
        s += [Paragraph("Onde agir", H2)] + [Paragraph(
            f"• <b>{o['bairro']}</b>{' (' + o['comunidades'] + ')' if o['comunidades'] else ''} — pressão "
            f"{o['pressao']:.0f}/100, crime característico {o['assinatura']}", TXT) for o in rec["onde"]]
        s += [Paragraph("Para quem", H2), Paragraph(rec["quem"]["texto"], TXT)]
        s += [Paragraph("O que fazer", H2)] + [Paragraph(f"• <b>{a['eixo']}</b>: {a['acao']}", TXT) for a in rec["acoes"]]
        i = rec["impacto"]
        s += [Paragraph("Quanto custa e o que se ganha", H2), Paragraph(
            f"Com R$ {charts.br(rec['orcamento_mi'], 1)} mi/ano: {charts.br(i['pessoas'])} pessoas atendidas, "
            f"{charts.br(i['evitadas'])} reincidências evitadas e R$ {charts.br(i['economia'] / 1e6, 1)} mi em custo "
            f"prisional evitado (saldo {'+' if i['saldo'] >= 0 else '−'}R$ {charts.br(abs(i['saldo']) / 1e6, 1)} mi). "
            f"Primeiros da fila: " + ", ".join(p["nome"] for p in rec["programas"]) + ".", TXT)]
        s += [Paragraph("Como medir", H2)] + [Paragraph(f"• {a['indicador']}", TXT) for a in rec["acoes"]]
        s += [Paragraph("Próximos 90 dias", H2)] + [Paragraph(f"<b>{e}</b> — {d}", TXT) for e, d in rec["plano"]]
        s += [Paragraph("Cuidados", H2)] + [Paragraph(f"• {c}", PEQ) for c in rec["cuidados"]]

    # Plano de ação por território
    s += [PageBreak(), Paragraph("Plano de ação por território", H2)]
    if not fichas.empty:
        linhas = [["Bairro", "Comunidades", "Crime assinatura (ISP)", "Público prioritário", "Programas"]]
        g = fichas.groupby("bairro")
        for bairro, gf in sorted(g, key=lambda x: -len(x[1]))[:12]:
            r = resumo[resumo["bairro"] == bairro].iloc[0]
            fx = gf["faixa_etaria"].value_counts().index[0]
            progs = gf["programas"].explode().value_counts().head(3).index
            linhas.append([bairro, r["comunidades"] or "—", f"{r['crime_caracteristico']} ({r['ql_caracteristico']:.1f}×)",
                           f"{fx} · {gf['crime'].value_counts().index[0]}", "; ".join(PROGRAMAS[c].nome for c in progs)])
        s.append(_tabela(linhas, [3.2, 3.2, 3.3, 3.6, 4.2]))

    # Diagnóstico de melhorias por território
    bairros_rec = sorted(fichas["bairro"].unique()) if 0 < fichas["bairro"].nunique() <= 4 else None
    s += [PageBreak(), Paragraph("Diagnóstico de melhorias por território", H2),
          Paragraph("Ações estruturais derivadas do crime predominante (ISP real) e do perfil social das fichas.", PEQ)]
    for d in diagnostico.diagnosticar(resumo, fichas if not fichas.empty else estado.fichas, bairros=bairros_rec, top=4):
        s += [Spacer(1, 6), Paragraph(f"<b>{d.bairro}</b> ({d.zona}) · pressão {d.pressao:.0f}/100 · "
                                      f"assinatura {d.assinatura}", TXT), Paragraph(d.resumo, PEQ)]
        acoes = sorted(d.acoes, key=lambda x: (x.eixo != eixo_foco, x.prioridade != "Alta")) if eixo_foco else d.acoes
        lin = [["Prioridade", "Eixo", "Ação", "Por quê", "Indicador"]]
        lin += [[a.prioridade, ("★ " if a.eixo == eixo_foco else "") + a.eixo, a.acao, a.justificativa, a.indicador]
                for a in acoes]
        t = _tabela(lin, [1.7, 2.2, 5.0, 5.4, 3.2])
        for i, a in enumerate(acoes, start=1):
            if a.eixo == eixo_foco:
                t.setStyle(TableStyle([("BACKGROUND", (0, i), (-1, i), colors.HexColor("#e8f1fd"))]))
        s.append(t)

    s += [Paragraph("Catálogo de programas", H2)]
    cat = [["Código", "Programa", "Status", "Público", "Custo/mês", "Base"]]
    cat += [[p.codigo, p.nome, p.status, p.publico, f"R$ {p.custo_mes:.0f}", p.referencia] for p in PROGRAMAS.values()]
    s.append(_tabela(cat, [1.3, 3.4, 1.8, 4.6, 1.9, 4.5]))

    if not fichas.empty:
        s += [Paragraph("Anexo — amostra de fichas de risco alto (fictícias)", H2)]
        am = fichas.sort_values("risco", ascending=False).head(15)
        lin = [["ID", "Nome", "Idade", "Local", "Crime", "Pass.", "Risco", "Programas"]]
        lin += [[r.id, r.nome, r.idade, r.local_prisao, r.crime, r.passagens, f"{r.risco:.0f}",
                 ", ".join(r.programas)] for r in am.itertuples()]
        s.append(_tabela(lin, [1.4, 3.6, 1.1, 2.8, 2.6, 1.1, 1.2, 3.7]))

    s += [Paragraph("Nota metodológica", H2), Paragraph(METODOLOGIA, PEQ)]
    doc.build(s, onFirstPage=_rodape, onLaterPages=_rodape)
    return destino
