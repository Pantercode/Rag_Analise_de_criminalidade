"""Painel em tempo real — abra http://127.0.0.1:8050 e use sem mexer em código.

    python app.py

* Filtros recalculam gráficos, achados e conclusões na hora.
* A cada minuto o painel verifica se há base nova do ISP (baixa a cada ISP_REFRESH_HOURS).
* Agente Claude + RAG híbrido responde perguntas e mostra a trilha de raciocínio e as fontes.
* Botões geram o PDF de tratativa e enviam pelo WhatsApp.
* Webhook /webhook: quem mandar "relatorio <bairro>" para o número da empresa recebe o PDF.
"""
from __future__ import annotations

import os
import threading
from datetime import datetime

import dash
import pandas as pd
from dash import ALL, Input, Output, State, dcc, html
from flask import request

import config
from src import (agent, avaliacao, charts, conclusions, diagnostico, email_envio, insights, pipeline, recomendacao,
                 whatsapp)
from src.classifier import simular_impacto
from src.report_pdf import ORGAOS, gerar_pdf
from src.synthetic import FAIXAS

T = "meely"
estado = pipeline.carregar()
ZONAS = ["Centro", "Zona Sul", "Zona Norte", "Zona Oeste"]
GRAPH_CFG = {"displaylogo": False, "displayModeBar": False, "locale": "pt-BR", "responsive": True}
GRAPH_CFG_3D = {"displaylogo": False, "displayModeBar": "hover", "locale": "pt-BR", "responsive": True,
                "modeBarButtonsToRemove": ["toImage"]}
TEAL = "#2ee6c5"

app = dash.Dash(
    __name__, title="RAIZ · Inteligência territorial contra o crime", update_title=None,
    suppress_callback_exceptions=True,
    meta_tags=[{"name": "viewport", "content": "width=device-width, initial-scale=1, maximum-scale=1"}],
    external_stylesheets=["https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600"
                          "&family=JetBrains+Mono:wght@400;500&display=swap"],
)
server = app.server


if os.getenv("LOG_TEMPOS") == "1":  # diagnóstico de desempenho: tempo de cada callback no servidor
    import time as _tempo
    from flask import g as _g

    @server.before_request
    def _inicio():
        _g._t0 = _tempo.perf_counter()

    @server.after_request
    def _fim(resp):
        if request.path.endswith("_dash-update-component"):
            alvo = (request.get_json(silent=True) or {}).get("output", "")[:60]
            print(f"[tempo] {(_tempo.perf_counter() - _g._t0) * 1000:7.0f} ms  {len(resp.get_data()) / 1024:6.0f} KB  {alvo}",
                  flush=True)
        return resp


@server.get("/healthz")
def healthz():
    """Resposta instantânea para o monitor que mantém o app acordado (não toca nos dados)."""
    return {"status": "ok", "base": estado.periodo}


def _aquecer():
    """Pré-calcula a visão inicial (sem filtros) e carrega o índice do RAG em segundo plano:
    quem abre o painel recebe as respostas prontas e a primeira pergunta ao agente já sai rápida."""
    import time as _t
    _t.sleep(1)
    padrao = {
        "atualizar_topo": (None, None, None, None, None), "atualizar_cubos": (None, None, None, None, None),
        "atualizar_2d": (None, None, None, None, None), "atualizar_ql": ("Tráfico de drogas", None, None, None, None, None),
        "atualizar_diagnostico": (None, None, None),
        "simulador": (None, None, None, None, config.CUSTO_PRESO_MES, config.MESES_PENA_MEDIA, 3),
        "atualizar_recomendacao": (None, None, None, None, 3, None),
    }
    for nome, args in padrao.items():
        try:
            MEMO_FUNCOES[nome](*args)
        except Exception as e:
            print(f"[aquecimento] {nome}: {e}")
    try:
        agent.indice()
    except Exception as e:
        print(f"[aquecimento] {e}")




# ------------------------------------------------------------------ peças visuais
def _dica(texto: str) -> html.Span:
    """'?' com explicação em linguagem simples (tooltip acessível por teclado)."""
    return html.Span("?", className="dica", tabIndex="0", role="note", **{"data-dica": texto, "aria-label": texto})


def tag(texto: str, tipo: str = "run") -> html.Span:
    simb = {"run": "∿", "idle": "◌", "fail": "⚠", "info": "◇"}[tipo]
    return html.Span(f"{simb} {texto}", className=f"tag tag-{tipo}")


def onda() -> html.Div:
    return html.Div(className="onda", children=[html.I() for _ in range(14)] + [html.Span("LIVE")])


def barras_icone() -> html.Div:
    return html.Div(className="stack-ico", children=[html.I() for _ in range(7)])


def secao_titulo(titulo: str, extra=None) -> html.Div:
    return html.Div(className="sec-head", children=[html.H2(titulo), extra or html.Span()])


def bloco_conclusao(c: dict) -> list:
    return [html.Ul([html.Li(a) for a in c["achados"]], className="achados"),
            html.Div([html.Span("CONCLUSÃO", className="mono teal"), html.P(c["conclusao"])], className="conclusao")]


def card_analise(id_: str, n: int, titulo: str, sub: str, tres_d: bool = False, largo: bool = False,
                 extra=None):
    return html.Section(id=id_, className="panel analise" + (" largo" if largo else ""), children=[
        html.Div(className="panel-head", children=[
            html.Div([html.Span(titulo, className="olho"),
                      html.H3(id=f"t-{id_}", className="manchete"),
                      html.P(sub, className="sub")]),
            extra if extra is not None else html.Span(),
        ]),
        dcc.Loading(dcc.Graph(id=f"g-{id_}", config=GRAPH_CFG_3D if tres_d else GRAPH_CFG), type="dot", color=TEAL),
        html.Div(id=f"c-{id_}", className="insight"),
    ])


def dropdown(id_, opcoes, placeholder):
    return dcc.Dropdown(id=id_, options=[{"label": o, "value": o} for o in opcoes], multi=True,
                        placeholder=placeholder, className="filtro")


def trace_item(t: dict) -> html.Div:
    return html.Div(className=f"trace-item {'erro' if t['status'] == 'erro' else ''}", children=[
        html.Span(t["hora"][:5], className="mono hora"),
        html.Div(className="trace-linha"),
        html.Div(className="trace-box", children=[html.Span("⬡ ", className="teal"), html.B(t["etapa"]),
                                                  html.Small(t.get("detalhe", ""))]),
    ])


def fonte_item(r) -> html.Div:
    ext = {"ficha": "REG", "bairro": "ISP", "programa": "PRG", "insight": "INS", "metodologia": "DOC"}[r.doc.tipo]
    return html.Div(className="fonte", children=[
        html.Div(className="arquivo", children=[html.Span(ext)]),
        html.Div(className="fonte-txt", children=[
            html.Span(f"{r.doc.tipo.upper()} · {r.doc.id}", className="mono"),
            html.P(r.doc.texto[:150] + "…"),
            html.Div(className="relev", children=[html.I(style={"width": f"{r.score * 100:.0f}%"})]),
            html.Small(" + ".join(r.fontes) or "boost de entidade", className="mono muted"),
        ]),
    ])


TRACE_INICIAL = [
    {"hora": datetime.now().strftime("%H:%M"), "etapa": "Base ISP-RJ carregada", "detalhe": estado.periodo, "status": "ok"},
    {"hora": datetime.now().strftime("%H:%M"), "etapa": "Fichas classificadas",
     "detalhe": f"{len(estado.fichas):,} perfis · risco · segmentos".replace(",", "."), "status": "ok"},
    {"hora": datetime.now().strftime("%H:%M"), "etapa": "Índice RAG híbrido",
     "detalhe": "palavras + caracteres + semântico (RRF + MMR)", "status": "ok"},
    {"hora": datetime.now().strftime("%H:%M"), "etapa": "Aguardando pergunta",
     "detalhe": "use o campo abaixo", "status": "ok"},
]

# Grupos de crime com cor fixa (slots 1-5 da paleta validada; a cor segue o grupo, nunca a posição)
GRUPOS = {
    "Patrimonial": (["Roubo", "Furto"], "#1fa896"),
    "Fraude": (["Estelionato"], "#d95926"),
    "Violência interpessoal": (["Lesão corporal", "Ameaça", "Estupro"], "#9085e9"),
    "Drogas": (["Tráfico de drogas", "Posse de drogas"], "#c98500"),
    "Letal": (["Homicídio (CVLI)"], "#d55181"),
}
GRUPO_DE = {c: g for g, (cs, _) in GRUPOS.items() for c in cs}
CURTO = {"Homicídio (CVLI)": "Homicídio", "Tráfico de drogas": "Tráfico", "Posse de drogas": "Posse de drogas",
         "Lesão corporal": "Lesão corporal"}


def _legenda():
    return html.Div(className="legenda", children=[
        html.Span([html.I(style={"background": cor}), g], className="leg") for g, (_, cor) in GRUPOS.items()])



# ------------------------------------------------------------------ layout
app.layout = html.Div(className="app", children=[
    dcc.Interval(id="tick", interval=60_000),
    dcc.Store(id="chat", data=[]),
    dcc.Download(id="download-pdf"),
    dcc.Store(id="wa-link"),
    dcc.Store(id="job-envio"),
    dcc.Interval(id="job-tick", interval=2500, disabled=True),
    dcc.Store(id="wa-dummy"),
    html.Div(id="tour", className="tour", children=[
        html.Div(className="tour-caixa", role="dialog", **{"aria-label": "Como usar o RAIZ"}, children=[
            html.H2("Como usar o RAIZ"),
            html.P("Um painel para decidir onde investir em prevenção, a partir dos dados oficiais do ISP-RJ.",
                   className="sub"),
            html.Ol(className="tour-passos", children=[
                html.Li([html.B("Escolha o território"),
                         html.Span("Use os filtros de zona, bairro, idade e crime. A página inteira se recalcula.")]),
                html.Li([html.B("Leia a conclusão"),
                         html.Span("O título de cada bloco já é a conclusão; o gráfico logo abaixo mostra a prova. "
                                   "Passe o mouse para ver os números.")]),
                html.Li([html.B("Pergunte ou envie"),
                         html.Span("Pergunte ao agente em português, na coluna da direita, ou envie o relatório em "
                                   "PDF por e-mail.")]),
            ]),
            html.Button("Começar", id="btn-tour-ok", className="btn-teal"),
        ]),
    ]),
    html.Div(id="modal-envio", className="modal", children=[
        html.Div(className="modal-caixa", children=[
            html.Button("✕", id="btn-fechar-envio", className="modal-fechar", title="Fechar"),
            html.Section(id="enviar", className="panel envio", children=[
                html.Div(className="panel-head", children=[
                    html.Div([html.Span("ENTREGA", className="mono muted"),
                              html.H3("Enviar relatório personalizado"),
                              html.P("O PDF sai com o nome do destinatário, carta de abertura e as ações do eixo do "
                                     "órgão dele em destaque, para o recorte filtrado acima.", className="sub")]),
                    html.Span(id="wa-modo", className="tag tag-info"),
                ]),
                html.Div(className="envio-grid", children=[
                    html.Div(className="envio-form", children=[
                        html.Label("NOME DO DESTINATÁRIO", className="mono muted"),
                        dcc.Input(id="dest-nome", placeholder="Ex.: Ana Souza", className="input"),
                        html.Label("ÓRGÃO / PERFIL", className="mono muted"),
                        dcc.Dropdown(id="dest-orgao", options=[{"label": o, "value": o} for o in ORGAOS],
                                     value=None, clearable=True, placeholder="Órgão (opcional)",
                                     className="filtro"),
                        html.Label("ENVIAR POR", className="mono muted"),
                        dcc.RadioItems(id="canal", value="email", className="canal", inline=True,
                                       options=[{"label": "✉ E-mail", "value": "email"},
                                                {"label": "✆ WhatsApp", "value": "whatsapp"}]),
                        html.Div(id="bloco-email", children=[
                            html.Label("E-MAIL DO DESTINATÁRIO · VÁRIOS SEPARADOS POR VÍRGULA", className="mono muted"),
                            dcc.Input(id="email-para", type="text", inputMode="email", autoComplete="email",
                                      placeholder="ana.souza@rio.rj.gov.br", className="input", debounce=False),
                            html.Small(id="email-ok", className="mono"),
                        ]),
                        html.Div(id="bloco-wa", style={"display": "none"}, children=[
                        html.Label("WHATSAPP · PAÍS · DDD · CELULAR", className="mono muted"),
                        html.Div(className="fone", children=[
                            dcc.Dropdown(id="wa-pais", options=[{"label": l, "value": v} for v, l in whatsapp.PAISES],
                                         value="55", clearable=False, searchable=False, className="filtro"),
                            dcc.Input(id="wa-ddd", placeholder="DDD", type="tel", maxLength=3, className="input",
                                      inputMode="numeric"),
                            dcc.Input(id="wa-numero", placeholder="9 9999-9999", type="tel", maxLength=11,
                                      className="input", inputMode="numeric"),
                        ]),
                        html.Small(id="wa-fone-ok", className="mono"),
                        ]),
                        html.Label("MENSAGEM PESSOAL (OPCIONAL)", className="mono muted"),
                        dcc.Textarea(id="dest-msg", placeholder="Ex.: Conforme conversamos na reunião de terça…",
                                     className="input", style={"height": "70px"}),
                        dcc.Checklist(id="incluir-ia", options=[{"label": " Incluir análise escrita pelo agente (IA)",
                                                                 "value": "ia"}], value=[], className="check"),
                        html.Div(className="envio-botoes", children=[
                            html.Button("✉ Enviar por e-mail", id="btn-wa", className="btn-teal"),
                            html.Button("⤓ Só baixar o PDF", id="btn-pdf", className="btn-ghost"),
                        ]),
                        dcc.Loading(html.Div(id="rel-status", className="rel-status"), type="dot", color=TEAL),
                        html.Small("No servidor gratuito o PDF leva de 1 a 3 minutos para ficar pronto. "
                                   "Pode continuar usando o painel enquanto isso.", className="muted aviso-pdf")
                        if config.PDF_MOTOR == "leve" else html.Span(),
                    ]),
                    html.Div(id="prev-email", className="em-preview", children=[
                        html.Div(className="em-head", children=[
                            html.Div([html.Small("De", className="muted"), html.Span(id="em-de")]),
                            html.Div([html.Small("Para", className="muted"), html.Span(id="em-para")]),
                            html.Div([html.Small("Assunto", className="muted"), html.B(id="em-assunto")]),
                        ]),
                        html.Div(id="em-corpo", className="em-corpo"),
                        html.Div(className="em-anexo", children=[
                            html.Div("PDF", className="wa-pdf"),
                            html.Div([html.B(id="em-arquivo"), html.Small("Anexo · PDF")])]),
                    ]),
                    html.Div(id="prev-wa", className="wa-preview", style={"display": "none"}, children=[
                        html.Div(className="wa-head", children=[html.Div("R", className="wa-av"),
                                                                html.Div([html.B("RAIZ"), html.Small("online")])]),
                        html.Div(className="wa-corpo", children=[
                            html.Div(className="wa-doc", children=[
                                html.Div("PDF", className="wa-pdf"),
                                html.Div([html.B(id="wa-arquivo"), html.Small("Documento · PDF")])]),
                            html.Div(id="wa-texto", className="wa-bolha"),
                        ]),
                    ]),
                ]),
            ]),

        ]),
    ]),

    html.Header(className="topbar", children=[
        html.Div(className="logo", children=[html.Div(className="logo-ico"), html.Span("raiz"), html.Small("inteligência territorial", className="logo-sub")]),
        html.Nav(className="tabs", children=[
            html.A("Painel", href="#painel", className="tab ativo"), html.A("Territórios", href="#territorios", className="tab"),
            html.A("Análises", href="#analises", className="tab"), html.A("Simulador", href="#sim", className="tab"),
            html.A("Recomendação", href="#recomendacao", className="tab"),
        ]),
        html.Div(className="top-dir", children=[
            html.Button("↻ Atualizar dados", id="btn-refresh", className="link", title="Baixa de novo a base do ISP-RJ"),
            html.Button("?", id="btn-ajuda", className="btn-ajuda", title="Como usar"),
            html.Button("✉ Enviar relatório", id="btn-abrir-envio", className="btn-topo"),
            html.Div("RJ", className="avatar"),
        ]),
    ]),

    html.Div(className="corpo", children=[
        # ======================= coluna principal
        html.Main(className="principal", id="topo", children=[
            html.Div(className="barra-filtros", children=[
                html.Div(className="recorte", children=[
                    html.Small("Você está vendo", className="muted"),
                    html.B(id="recorte-txt", children="Toda a capital"),
                ]),
                html.Div(className="filtros", children=[
                    dropdown("f-zona", ZONAS, "Zona"),
                    dropdown("f-bairro", sorted(estado.resumo["bairro"]), "Bairro ou comunidade"),
                    dropdown("f-faixa", FAIXAS, "Idade"),
                    dropdown("f-crime", charts.CRIMES_IND, "Crime"),
                    html.Button("Limpar filtros", id="btn-limpar", className="btn-limpar"),
                ]),
            ]),

            html.Section(className="hero", id="painel", children=[
                tag("Ao vivo", "run"),
                html.Div(className="hero-grid", children=[
                    dcc.Graph(id="g-nuvem", className="nuvem", config=GRAPH_CFG_3D, style={"height": "300px"}),
                    html.Div(className="hero-info", children=[
                        html.Div(className="hero-top", children=[
                            html.H3(id="hero-titulo"), html.Span(id="hero-n", className="mono muted")]),
                        html.Div(className="metricas", children=[
                            html.Div(className="metrica", children=[barras_icone(), html.Div([
                                html.Div(id="m-jovens", className="big teal"),
                                html.Small(id="m-jovens-sub", className="mono")])]),
                            html.Div(className="metrica", children=[barras_icone(), html.Div([
                                html.Div(id="m-risco", className="big"),
                                html.Small(["Risco médio de reincidência ",
                                            _dica("De 0 a 100: chance estimada de a pessoa voltar a ser presa, "
                                                  "pela idade, passagens, escola, trabalho, renda, drogas e arma.")],
                                           className="mono muted")])]),
                        ]),
                        html.Div(className="hero-rodape", children=[
                            html.P(id="hero-desc", className="desc"), onda()]),
                    ]),
                ]),
                html.Div(className="hero-barra", children=[
                    html.Span(["❚❚ ", html.Span(id="periodo")], className="teal"),
                    html.Span(id="status-fonte", className="mono muted"),
                ]),
            ]),

            html.Div(className="mini-cards", children=[
                html.Section(className="mini", children=[
                    html.Div(className="mini-viz", children=[tag("Adolescentes", "idle"),
                                                             dcc.Graph(id="g-mini-adol", config=GRAPH_CFG, style={"height": "150px"})]),
                    html.Div(className="mini-txt", children=[html.P(id="mini-adol-txt"),
                                                             html.Div(className="mini-rodape", children=[
                                                                 html.Button("Ver só adolescentes", id="btn-mini-adol",
                                                                             className="btn-mini")])]),
                ]),
                html.Section(className="mini", children=[
                    html.Div(className="mini-viz", children=[tag("Em alta", "fail"),
                                                             dcc.Graph(id="g-mini-alerta", config=GRAPH_CFG, style={"height": "150px"})]),
                    html.Div(className="mini-txt", children=[html.P(id="mini-alerta-txt"),
                                                             html.Div(className="mini-rodape", children=[
                                                                 html.Button("Ver este crime", id="btn-mini-alerta",
                                                                             className="btn-mini")])]),
                ]),
            ]),

            html.Div(id="territorios", children=[
                secao_titulo("Crimes predominantes por bairro", _legenda()),
                html.P("ISP-RJ · últimos 12 meses · barra = composição dos registros · etiquetas = crimes acima da "
                       "média da cidade (quociente locacional)", className="sub", style={"marginTop": "-10px"}),
                html.Div(id="filtro-ativo", className="filtro-ativo", style={"display": "none"}, children=[
                    html.Span(id="filtro-ativo-txt"),
                    html.Button("← Voltar para todos os bairros", id="btn-voltar", className="btn-voltar"),
                ]),
                html.Div(id="tabela-territorios", className="tabela"),
                html.Div(id="conclusao-tabela", className="insight"),
            ]),
            html.Div(id="diagnostico", children=[
                secao_titulo("Diagnóstico de melhorias por território",
                             html.Span("ações estruturais · prioridade · indicador", className="mono muted")),
                html.Div(id="diag-cards", className="diag-grid"),
            ]),

            html.Div(id="analises", className="grade", children=[
                card_analise("volume", 1, "Cubo de volume", "Pressão (casos × risco) · Idade × Renda familiar × Gravidade", True),
                card_analise("cubo", 2, "Cubo de risco", "Idade × crime × zona · tamanho = casos · cor = risco · clique num cubo para filtrar", True),
                card_analise("faixa", 3, "Crime predominante por faixa etária", "% de cada crime em cada idade · clique numa célula para filtrar"),
                card_analise("tend", 4, "O que sobe e o que cai",
                             "Últimos 12 meses vs. 12 anteriores · vermelho = cresce · clique numa barra para filtrar o crime"),
                card_analise("ql", 5, "Onde cada crime se concentra",
                             "Escolha o crime · vermelho = acima da média da cidade · clique numa barra para filtrar o bairro", largo=True,
                             extra=dcc.Dropdown(id="ql-crime", options=[{"label": c, "value": c} for c in charts.CRIMES],
                                                value="Tráfico de drogas", clearable=False, searchable=False,
                                                className="filtro", style={"minWidth": "220px"})),
                card_analise("adol", 6, "Adolescentes",
                             "% das prisões que são de adolescentes · clique numa barra para filtrar o bairro"),
                card_analise("sankey", 7, "Do perfil ao programa",
                             "verde = programa já existe · laranja = programa proposto (ainda não existe)"),
            ]),

            html.Section(id="sim", className="panel largo", children=[
                html.Div(className="panel-head", children=[
                    html.Div([html.Span("Simulador de impacto", className="olho"),
                              html.H3(id="t-sim", className="manchete"),
                              html.P("Se eu tiver este orçamento, o que financio primeiro e o que ganho com isso?",
                                     className="sub")]),
                    html.Span()]),
                html.Div(className="sliders s3", children=[
                    html.Div([html.Label("ORÇAMENTO ANUAL · R$ MILHÕES", className="mono teal"),
                              dcc.Slider(id="s-orc", min=0.5, max=15, step=0.5, value=3,
                                         marks={v: f"{v:g}" for v in (0.5, 3, 6, 9, 12, 15)})]),
                    html.Div([html.Label("CUSTO DE CUSTÓDIA · R$/MÊS", className="mono muted"),
                              dcc.Slider(id="s-custo", min=1500, max=6000, step=250, value=config.CUSTO_PRESO_MES,
                                         marks={v: f"{v / 1000:g} mil" for v in (1500, 3000, 4500, 6000)})]),
                    html.Div([html.Label("PENA MÉDIA EVITADA · MESES", className="mono muted"),
                              dcc.Slider(id="s-pena", min=6, max=60, step=6, value=config.MESES_PENA_MEDIA,
                                         marks={v: str(v) for v in (6, 24, 42, 60)})]),
                ]),
                html.Div(id="sim-historia", className="historia"),
                html.Div(className="sim-grid", children=[
                    html.Div([html.P("Quanto cada programa devolve por R$ 1", className="mono muted"),
                              dcc.Loading(dcc.Graph(id="g-sim", config=GRAPH_CFG), type="dot", color=TEAL)]),
                    html.Div([html.P("Curva do orçamento: retorno decrescente", className="mono muted"),
                              dcc.Loading(dcc.Graph(id="g-sim-curva", config=GRAPH_CFG), type="dot", color=TEAL)]),
                ]),
                html.Div(id="c-sim", className="insight"),
            ]),
            html.Section(id="recomendacao", className="recomendacao", children=[
                html.Div(className="rec-cab", children=[
                    html.Span("Recomendação para o recorte", className="olho"),
                    html.H2(id="rec-titulo"),
                    html.P(id="rec-sub", className="sub"),
                ]),
                html.Div(id="rec-corpo"),
                html.Div(className="rec-acoes", children=[
                    html.Button("✉ Enviar esta recomendação", id="btn-enviar-rec", className="btn-teal"),
                    html.Small("Usa o orçamento do simulador acima. Mude os filtros ou o orçamento e a "
                               "recomendação se refaz.", className="muted"),
                ]),
            ]),
            html.Footer("Números por bairro: ISP-RJ (dados abertos, reais). Fichas individuais: fictícias e calibradas "
                        "(LGPD). Efeitos de programas: premissas ilustrativas.", className="rodape"),
        ]),

        # ======================= coluna direita
        html.Aside(className="lateral", children=[
            html.Section(className="bloco", children=[
                html.Div(className="bloco-head", children=[html.H4("Ocorrências por mês"),
                                                           html.Span("últimos 12 meses", className="mono muted")]),
                html.P(id="pulso-txt", className="explica"),
                dcc.Graph(id="g-pulso", config=GRAPH_CFG),
                html.Div(className="stats3", children=[
                    html.Div([html.Small("Registros no ano", className="muted"), html.B(id="st-reg", className="teal")]),
                    html.Div([html.Small("Presos e apreendidos", className="muted"), html.B(id="st-pri")]),
                    html.Div([html.Small("Eram adolescentes", className="muted"), html.B(id="st-adol")]),
                ]),
            ]),
            html.Section(className="bloco", id="qualidade", children=[
                html.Div(className="bloco-head", children=[html.H4(["Qualidade da IA ", _dica("Medida com perguntas de resposta conhecida. "
                                                         "Assertividade do RAG: % de vezes em que o documento certo "
                                                         "aparece entre os 5 primeiros. Acurácia do agente: % de "
                                                         "respostas finais corretas.")]),
                                                           html.Span(id="q-data", className="mono muted")]),
                html.Div(id="q-conteudo"),
            ]),
            html.Section(className="bloco", id="agente", children=[
                html.Div(className="bloco-head", children=[html.H4("Como o agente pensou"),
                                                           html.Span("passo a passo", className="mono muted")]),
                html.P("Cada pergunta feita ao agente aparece aqui: o que ele consultou, em que ordem e quanto "
                       "custou. Serve para conferir de onde veio cada número.", className="explica"),
                dcc.Loading(html.Div(id="trace", className="trace", children=[trace_item(t) for t in TRACE_INICIAL]),
                            type="dot", color=TEAL),
                html.Div(id="chat-log", className="chat-log"),
                html.Div(className="chat-input", children=[
                    dcc.Input(id="pergunta", placeholder="Pergunte ao agente… ex.: tratativa para a Maré",
                              n_submit=0, className="input", autoComplete="off"),
                    html.Button("➤", id="btn-perguntar", className="btn-enviar"),
                ]),
                html.Div(className="sugestoes", children=[
                    html.Button(s, id={"type": "sug", "i": i}, className="sug")
                    for i, s in enumerate(["Onde o tráfico predomina?", "Programa para adolescentes de roubo",
                                           "Resuma a Maré", "Qual pacote tem melhor retorno?"])]),
            ]),
            html.Section(className="bloco", children=[
                html.Div(className="bloco-head", children=[html.H4("Fontes consultadas"),
                                                           html.Span("fontes do RAG", className="mono muted")]),
                html.Div(id="fontes", className="fontes", children=[
                    html.Div(className="fonte", children=[
                        html.Div(className="arquivo", children=[html.Span("ISP")]),
                        html.Div(className="fonte-txt", children=[
                            html.Span("ÍNDICE PRONTO", className="mono"),
                            html.P(f"{len(estado.resumo)} delegacias reais, {len(estado.fichas):,} fichas, "
                                   f"11 programas e cartões de insight indexados.".replace(",", "."))])])]),
            ]),
        ]),
    ]),
])


# ------------------------------------------------------------------ helpers
def _filtrados(zona, bairro, faixa, crime) -> pd.DataFrame:
    return pipeline.filtrar(estado.fichas, zona, bairro, faixa, crime)


def _resumo_f(zona, bairro) -> pd.DataFrame:
    r = estado.resumo
    if zona:
        r = r[r["zona"].isin(zona)]
    if bairro:
        r = r[r["bairro"].isin(bairro)]
    return r


def _filtros_txt(zona, bairro, faixa, crime) -> str:
    return " · ".join(", ".join(x) for x in (zona, bairro, faixa, crime) if x) or "Toda a capital"


def _tabela(res: pd.DataFrame, selecionados=None):
    selecionados = set(selecionados or [])
    cab = html.Div(className="linha cab mono", children=[html.Span(c) for c in (
        "TERRITÓRIO", "COMPOSIÇÃO DOS CRIMES · 3 PREDOMINANTES", "ACIMA DA MÉDIA DA CIDADE", "ADOLESC.",
        "REGISTROS", "")])
    linhas = [cab]
    crimes = list(charts.CRIMES)
    for _, r in res.sort_values("total_ocorrencias", ascending=False).iterrows():
        tot = r["total_ocorrencias"] or 1
        ant = sum(r[f"{c}_ant"] for c in charts.CRIMES.values())
        var = (r["total_ocorrencias"] - ant) / ant if ant else 0
        p = r["pct_adolescentes"] * 100
        segs = [html.I(style={"width": f"{100 * sum(r[c] for c in cs) / tot:.2f}%", "background": cor},
                       title=f"{g}: {100 * sum(r[c] for c in cs) / tot:.0f}%")
                for g, (cs, cor) in GRUPOS.items()]
        top3 = sorted(crimes, key=lambda c: -r[c])[:3]
        top_txt = [html.Span([html.I(className="pt", style={"background": GRUPOS[GRUPO_DE[c]][1]}),
                              html.B(CURTO.get(c, c)), f" {100 * r[c] / tot:.0f}%",
                              html.Small(f" · {charts.br(r[c])}", className="muted")], className="top-c")
                   for c in top3]
        acima = sorted([(c, float(r[f"QL_{c}"])) for c in crimes
                        if pd.notna(r[f"QL_{c}"]) and r[f"QL_{c}"] >= 1.15], key=lambda x: -x[1])
        chips = [html.Span(f"{CURTO.get(c, c)} {charts.br(q, 1)}×", className="chip-ql" + (" forte" if q >= 1.8 else ""))
                 for c, q in acima[:4]] or [html.Span("na média ou abaixo", className="muted mono")]
        linhas.append(html.Div(className="linha", children=[
            html.Span([html.B(r["bairro"]), html.Small(r["comunidades"] or r["zona"], className="muted")], className="terr"),
            html.Div(className="comp", children=[html.Div(segs, className="barra-comp"), html.Div(top_txt, className="tops")]),
            html.Div(chips, className="chips"),
            html.Span(html.Div(f"{p:.0f}%", className="anel", style={"--p": f"{min(p * 2.5, 100):.0f}"})),
            html.Span([charts.br(r["total_ocorrencias"]), html.Br(),
                       html.Small(f"{'↗' if var > 0 else '↘'} {var:+.1%}", className="alerta" if var > 0 else "teal")],
                      className="mono"),
            html.Button("← Voltar" if r["bairro"] in selecionados else "Detalhes",
                        id={"type": "det", "bairro": r["bairro"]},
                        className="btn-det" + (" ativo" if r["bairro"] in selecionados else "")),
        ]))
    return linhas


def _conclusao_tabela(res: pd.DataFrame) -> list:
    if res.empty:
        return []
    crimes = list(charts.CRIMES)
    dom = res[crimes].idxmax(axis=1).value_counts()
    achados = [f"{c} é o crime mais registrado em {n} de {len(res)} territórios." for c, n in dom.items()]
    for c in ["Roubo", "Tráfico de drogas", "Homicídio (CVLI)", "Estelionato"]:
        col = f"QL_{c}"
        t = res.dropna(subset=[col]).sort_values(col, ascending=False).head(3)
        if len(t) and t[col].iloc[0] >= 1.15:
            achados.append(f"{c} acima da média: " + ", ".join(
                f"{x['bairro']}{' (' + x['comunidades'] + ')' if x['comunidades'] else ''} {charts.br(x[col], 1)}×"
                for _, x in t.iterrows() if x[col] >= 1.15) + ".")
    patr = res[["Roubo", "Furto"]].sum().sum() / res["total_ocorrencias"].sum()
    return bloco_conclusao({"achados": achados, "conclusao": (
        f"Crimes patrimoniais (roubo + furto) somam {patr:.0%} de todos os registros: são o problema de "
        f"volume em quase todo território. Mas o que diferencia cada bairro está na coluna 'acima da média': "
        f"é ela que deve definir o tipo de investimento (escola e emprego onde há roubo; urbanização e "
        f"saída do tráfico onde há drogas; mediação onde há homicídio; letramento digital onde há golpes).")})


def _mini(f: pd.DataFrame, dica: str = "", vazio_msg: str = "Nenhuma ficha neste recorte"):
    fig = charts.nuvem_casos(f, T, max_pts=220, dica=dica, vazio_msg=vazio_msg)
    fig.update_layout(height=150, scene_camera=dict(eye=dict(x=1.9, y=1.2, z=0.6)))
    fig.update_traces(marker_showscale=False, selector=dict(mode="markers"))
    return fig


ROTULO_CAT = {"território": "Perguntas sobre um bairro", "programa": "Qual programa social usar",
              "perfil": "Perfil por idade e crime", "ficha (nome)": "Achar uma pessoa pelo nome",
              "ficha (atributos)": "Achar casos por características"}


def _cor(v):
    return "#2ee6c5" if v >= 80 else "#c98500" if v >= 60 else "#e66767"


def _gauge(valor, rotulo, sub):
    v = 0 if valor is None else float(valor)
    return html.Div(className="gauge", children=[
        html.Div(className="gauge-anel", style={"--p": f"{v:.0f}", "--c": _cor(v)},
                 children=[html.B("—" if valor is None else f"{v:.0f}"), html.Small("de 100")]),
        html.Div([html.B(rotulo), html.Small(sub, className="muted")]),
    ])


def _qualidade():
    d = avaliacao.carregar()
    rag, ag = d.get("rag"), d.get("agente")
    if not rag:
        return [html.Small("Medindo a qualidade da busca (leva cerca de 1 minuto)…", className="muted")], ""
    r = rag["assertividade"]
    filhos = [
        html.P("Testamos a IA com perguntas cuja resposta certa já sabemos. Assim dá para saber o quanto confiar "
               "em cada tipo de resposta.", className="explica"),
        _gauge(r, "Busca de informações",
               f"Em {r:.0f} de cada 100 perguntas de teste, a informação certa veio entre as 5 primeiras "
               f"({rag['perguntas']} perguntas)."),
    ]
    if ag:
        filhos.append(_gauge(ag["acuracia"], "Respostas do agente",
                             f"Acertou {round(ag['acuracia'] * ag['perguntas'] / 100)} de {ag['perguntas']} perguntas "
                             f"de teste, em ~{ag['segundos_medio']:.0f} s cada."))
    else:
        filhos.append(_gauge(None, "Respostas do agente", "Ainda não testado. Rode: python -m src.avaliacao --agente"))
    cats = rag["modos"]["hibrido"]["categorias"]
    filhos.append(html.Small("Acerto por tipo de pergunta", className="q-tit"))
    filhos.append(html.Div(className="q-cats", children=[
        html.Div(className="q-cat", children=[
            html.Span(ROTULO_CAT.get(c, c)),
            html.Div(className="q-barra", children=[html.I(style={"width": f"{v['score']}%",
                                                                  "background": _cor(v["score"])})]),
            html.B(f"{v['score']:.0f}", style={"color": _cor(v["score"])})])
        for c, v in sorted(cats.items(), key=lambda kv: -kv[1]["score"])]))
    fortes = [ROTULO_CAT.get(c, c).lower() for c, v in cats.items() if v["score"] >= 80]
    fracos = [(ROTULO_CAT.get(c, c).lower(), v["score"]) for c, v in cats.items() if v["score"] < 70]
    veredito = "Pode confiar para " + (", ".join(fortes) if fortes else "consultas gerais") + "."
    if fracos:
        veredito += " Confira na ficha antes de usar quando for " + ", ".join(f"{n} ({s:.0f})" for n, s in fracos) + "."
    filhos.append(html.Div(veredito, className="q-veredito"))
    base = max((rag["modos"][m]["assertividade"] for m in rag["modos"] if m != "hibrido"), default=0)
    if base:
        filhos.append(html.Small(f"Nossa busca combinada acerta {r / base:.1f}× mais que uma busca simples por "
                                 f"palavras ({r:.0f} contra {base:.0f}).", className="muted q-nota"))
    em = (rag.get("em", "") or "")
    data = f"testado em {em[8:10]}/{em[5:7]} às {em[11:16]}" if len(em) >= 16 else ""
    return filhos, data


@app.callback(Output("q-conteudo", "children"), Output("q-data", "children"), Input("tick", "n_intervals"))
def painel_qualidade(_):
    threading.Thread(target=avaliacao.garantir_rag, daemon=True).start()
    return _qualidade()



# ------------------------------------------------------------------ memória de respostas
# Em servidor fraco (Render gratuito: 0,1 CPU) cada gráfico custa caro. Cada combinação de filtros é
# calculada uma vez e reaproveitada; o gatilho "periodo" (texto que muda a cada checagem) não entra na chave.
from collections import OrderedDict

_memo_cache: OrderedDict = OrderedDict()
_memo_lock = threading.Lock()
MEMO_FUNCOES: dict = {}


def _norm(v):
    if isinstance(v, (list, tuple)):
        return tuple(sorted(map(str, v))) or None
    return v


def memo(ignorar_ultimo: bool = True, maximo: int = 24):
    def deco(fn):
        def wrapper(*args):
            chave_args = args[:-1] if ignorar_ultimo else args
            chave = (fn.__name__, estado.fonte_mtime) + tuple(_norm(a) for a in chave_args)
            with _memo_lock:
                if chave in _memo_cache:
                    _memo_cache.move_to_end(chave)
                    return _memo_cache[chave]
            r = fn(*args)
            # figuras viram dicionários simples: o objeto Plotly pesa várias vezes mais na memória
            if isinstance(r, (list, tuple)):
                r = type(r)(x.to_plotly_json() if isinstance(x, charts.go.Figure) else x for x in r)
            elif isinstance(r, charts.go.Figure):
                r = r.to_plotly_json()
            with _memo_lock:
                _memo_cache[chave] = r
                while len(_memo_cache) > maximo:
                    _memo_cache.popitem(last=False)
            return r
        wrapper.__name__ = fn.__name__
        MEMO_FUNCOES[fn.__name__] = wrapper
        return wrapper
    return deco

# ------------------------------------------------------------------ callbacks
@app.callback(Output("f-zona", "value", allow_duplicate=True), Output("f-bairro", "value", allow_duplicate=True),
              Output("f-faixa", "value", allow_duplicate=True), Output("f-crime", "value", allow_duplicate=True),
              Input("g-ql", "clickData"), Input("g-adol", "clickData"), Input("g-faixa", "clickData"),
              Input("g-tend", "clickData"), Input("g-cubo", "clickData"),
              Input("g-nuvem", "clickData"), Input("g-mini-adol", "clickData"), Input("g-mini-alerta", "clickData"),
              Input("btn-mini-adol", "n_clicks"), Input("btn-mini-alerta", "n_clicks"),
              State("f-zona", "value"), State("f-bairro", "value"), State("f-faixa", "value"), State("f-crime", "value"),
              prevent_initial_call=True)
def filtrar_pelo_grafico(_ql, _adol, _fx, _tend, _cubo, _nuvem, _madol, _malerta, _badol, _balerta,
                         zona, bairro, faixa, crime):
    """Clicar numa barra/célula/cubo aplica o filtro; clicar de novo no mesmo item desfaz."""
    nada = (dash.no_update,) * 4
    gid = dash.ctx.triggered_id
    dado = dash.ctx.triggered[0]["value"] if dash.ctx.triggered else None
    adol = "12-17 (adolescente)"
    if gid in ("g-mini-adol", "btn-mini-adol"):
        if not dado:
            return nada
        return dash.no_update, dash.no_update, ([] if (faixa or []) == [adol] else [adol]), dash.no_update
    if gid in ("g-mini-alerta", "btn-mini-alerta"):
        sobe = _crime_em_alta(zona, bairro)
        if not dado or sobe not in charts.CRIMES_IND:
            return nada
        return dash.no_update, dash.no_update, dash.no_update, ([] if (crime or []) == [sobe] else [sobe])
    if not isinstance(dado, dict) or not dado.get("points"):
        return nada
    pt = dado["points"][0]
    if gid in ("g-ql", "g-adol"):
        b = pt.get("customdata")
        b = b[0] if isinstance(b, list) else b
        if not b:
            return nada
        return dash.no_update, ([] if (bairro or []) == [b] else [b]), dash.no_update, dash.no_update
    if gid == "g-faixa":
        fx = next((f for f in FAIXAS if f.startswith(str(pt.get("y")))), None)
        cr = pt.get("x")
        if not fx or cr not in charts.CRIMES_IND:
            return nada
        mesmo = (faixa or []) == [fx] and (crime or []) == [cr]
        return dash.no_update, dash.no_update, ([] if mesmo else [fx]), ([] if mesmo else [cr])
    if gid == "g-tend":
        cr = insights.INV_CURTO.get(pt.get("y"), pt.get("y"))
        if cr not in charts.CRIMES_IND:
            return nada
        return dash.no_update, dash.no_update, dash.no_update, ([] if (crime or []) == [cr] else [cr])
    if gid == "g-cubo":
        cd = pt.get("customdata")
        if not cd or len(cd) < 3:
            return nada
        return [cd[2]], [], [cd[0]], [cd[1]]
    if gid == "g-nuvem":  # uma pessoa -> casos parecidos: mesmo bairro e mesmo crime
        cd = pt.get("customdata")
        if not cd or len(cd) < 3:
            return nada
        cr, b = cd[1], cd[2]
        mesmo = (bairro or []) == [b] and (crime or []) == [cr]
        return dash.no_update, ([] if mesmo else [b]), dash.no_update, ([] if mesmo else [cr])
    return nada


def _texto_alerta(sobe, variacao, f_alerta, crime, bairro, zona) -> str:
    onde = ", ".join(bairro) if bairro else (", ".join(zona) if zona else "na capital")
    onde = onde if onde == "na capital" else f"em {onde}"
    base = f"{sobe} é o crime que mais cresce {onde}: {variacao:+.0%} vs. 12 meses anteriores (ISP)."
    if len(f_alerta):
        return base + f" {charts.br(len(f_alerta))} fichas de {sobe.lower()} no recorte."
    if crime and sobe not in crime:
        return base + f" Ele não aparece nas fichas porque o filtro de crime está em {', '.join(crime)}."
    if sobe not in charts.CRIMES_IND:
        return base + " Não há fichas individuais para este tipo de crime; veja o ranking por bairro."
    return base + " Nenhuma ficha deste crime no recorte atual."


def _crime_em_alta(zona, bairro) -> str:
    res = _resumo_f(zona, bairro)
    var = {c: (res[c].sum() - res[f"{col}_ant"].sum()) / res[f"{col}_ant"].sum()
           for c, col in charts.CRIMES.items() if res[f"{col}_ant"].sum() > 30}
    return max(var, key=var.get) if var else ""


@app.callback(Output("btn-mini-adol", "children"), Output("btn-mini-alerta", "children"),
              Output("btn-mini-alerta", "style"),
              Input("f-zona", "value"), Input("f-bairro", "value"), Input("f-faixa", "value"), Input("f-crime", "value"))
def rotulos_mini(zona, bairro, faixa, crime):
    adol = "Voltar para todas as idades" if (faixa or []) == ["12-17 (adolescente)"] else "Ver só adolescentes"
    sobe = _crime_em_alta(zona, bairro)
    if sobe not in charts.CRIMES_IND:
        return adol, "", {"display": "none"}
    nome = insights.CURTO.get(sobe, sobe).lower()
    alerta = "Voltar para todos os crimes" if (crime or []) == [sobe] else f"Ver só {nome}"
    return adol, alerta, {}


@app.callback(Output("pulso-txt", "children"),
              Input("f-zona", "value"), Input("f-bairro", "value"), Input("periodo", "children"))
def pulso_texto(zona, bairro, _):
    res = _resumo_f(zona, bairro)
    return insights.pulso_manchete(estado.isp, bairro or (list(res["bairro"]) if zona else None))


@app.callback(Output("rec-titulo", "children"), Output("rec-sub", "children"), Output("rec-corpo", "children"),
              Input("f-zona", "value"), Input("f-bairro", "value"), Input("f-faixa", "value"),
              Input("f-crime", "value"), Input("s-orc", "value"), Input("periodo", "children"))
@memo(ignorar_ultimo=True)
def atualizar_recomendacao(zona, bairro, faixa, crime, orc, _):
    f = _filtrados(zona, bairro, faixa, crime)
    res = _resumo_f(zona, bairro)
    rec = recomendacao.gerar(f, res, estado.resumo, estado.fichas, float(orc or 3), _filtros_txt(zona, bairro, faixa, crime))
    if not rec:
        return "Nenhum caso com esses filtros", "Remova um filtro para gerar a recomendação.", []
    i = rec["impacto"]
    saldo_pos = i["saldo"] >= 0
    colunas = html.Div(className="rec-grid", children=[
        html.Div(className="rec-col", children=[
            html.H4("Onde agir"),
            html.Ul([html.Li([html.B(o["bairro"]), html.Small(o["comunidades"] or "", className="muted"),
                              html.Span(f"pressão {o['pressao']:.0f}/100 · {o['assinatura']}", className="rec-meta")])
                     for o in rec["onde"]])]),
        html.Div(className="rec-col", children=[
            html.H4("Para quem"),
            html.P([html.B(f"{rec['quem']['faixa'].split(' (')[0]} anos · {rec['quem']['crime'].lower()}")]),
            html.P(rec["quem"]["texto"], className="muted")]),
        html.Div(className="rec-col", children=[
            html.H4("O que fazer"),
            html.Ul([html.Li([html.Span(a["eixo"], className="rec-eixo"), a["acao"]]) for a in rec["acoes"]])]),
        html.Div(className="rec-col", children=[
            html.H4("Quanto custa e o que se ganha"),
            html.P([html.B(f"R$ {charts.br(i['investimento'] / 1e6, 1)} mi/ano"), " → ",
                    html.B(f"{charts.br(i['pessoas'])} pessoas"), " atendidas e ",
                    html.B(f"{charts.br(i['evitadas'])} reincidências"), " evitadas."]),
            html.P(["Saldo fiscal: ", html.B(f"{'+' if saldo_pos else '−'}R$ {charts.br(abs(i['saldo']) / 1e6, 1)} mi",
                                             className="teal" if saldo_pos else "alerta")]),
            html.Small("Pelo maior retorno por real, o orçamento financia primeiro: "
                       + ", ".join(p["nome"] for p in rec["programas"]) + ".", className="muted")]),
    ])
    plano = html.Div(className="rec-plano", children=[
        html.H4("Próximos 90 dias"),
        html.Ol([html.Li([html.B(e), html.Span(d)]) for e, d in rec["plano"]])])
    medir = html.Div(className="rec-medir", children=[
        html.H4("Como saber se funcionou"),
        html.Ul([html.Li(a["indicador"]) for a in rec["acoes"]]),
        html.H4("Cuidados"),
        html.Ul([html.Li(c) for c in rec["cuidados"]], className="muted")])
    sub = f"Recorte: {rec['filtros']} · orçamento de R$ {charts.br(rec['orcamento_mi'], 1)} mi/ano (simulador)"
    return rec["titulo"], sub, [colunas, html.Div(className="rec-baixo", children=[plano, medir])]


@app.callback(Output("modal-envio", "className", allow_duplicate=True), Input("btn-enviar-rec", "n_clicks"),
              prevent_initial_call=True)
def enviar_recomendacao(_):
    return "modal aberto"

@app.callback(Output("f-zona", "value"), Output("f-faixa", "value"), Output("f-crime", "value"),
              Output("f-bairro", "value", allow_duplicate=True),
              Input("btn-limpar", "n_clicks"), prevent_initial_call=True)
def limpar_filtros(_):
    return [], [], [], []


@app.callback(Output("recorte-txt", "children"),
              Input("f-zona", "value"), Input("f-bairro", "value"), Input("f-faixa", "value"), Input("f-crime", "value"))
def recorte(zona, bairro, faixa, crime):
    n = len(_filtrados(zona, bairro, faixa, crime))
    return f"{_filtros_txt(zona, bairro, faixa, crime)} · {charts.br(n)} casos"

@app.callback(Output("modal-envio", "className"), Input("btn-abrir-envio", "n_clicks"),
              Input("btn-fechar-envio", "n_clicks"), prevent_initial_call=True)
def abrir_fechar_envio(_, __):
    return "modal aberto" if dash.ctx.triggered_id == "btn-abrir-envio" else "modal"


@app.callback(Output("f-bairro", "options"), Input("f-zona", "value"))
def opcoes_bairro(zona):
    return [{"label": b, "value": b} for b in sorted(_resumo_f(zona, None)["bairro"])]


@app.callback(Output("f-bairro", "value"), Input({"type": "det", "bairro": ALL}, "n_clicks"),
              Input("btn-voltar", "n_clicks"), State("f-bairro", "value"), prevent_initial_call=True)
def detalhes(cliques, voltar, atual):
    gatilho = dash.ctx.triggered_id
    if gatilho == "btn-voltar":
        return [] if voltar else dash.no_update
    if not any(cliques or []):
        return dash.no_update
    b = gatilho["bairro"]
    return [] if (atual or []) == [b] else [b]  # clicar de novo no mesmo bairro = voltar


@app.callback(Output("filtro-ativo", "style"), Output("filtro-ativo-txt", "children"),
              Input("f-bairro", "value"), Input("f-zona", "value"))
def faixa_filtro(bairro, zona):
    if not bairro:
        return {"display": "none"}, ""
    return {}, [html.Span("◉ ", className="teal"), "Mostrando: ", html.B(", ".join(bairro)),
                html.Small(" · os gráficos, o diagnóstico e o PDF seguem este recorte", className="muted")]


@app.callback(Output("status-fonte", "children"), Output("periodo", "children"),
              Input("tick", "n_intervals"), Input("btn-refresh", "n_clicks"))
def atualizar_fonte(_, __):
    global estado
    estado = pipeline.carregar(forcar_download=dash.ctx.triggered_id == "btn-refresh")
    return (f"checado {datetime.now():%H:%M:%S}",
            f"ISP-RJ {estado.periodo} · {len(estado.resumo)} delegacias")


EIXO_ICO = {"Educação": "✎", "Trabalho e renda": "⚒", "Urbanismo": "⌂", "Saúde": "✚",
            "Proteção social": "◎", "Segurança e justiça": "⚖"}


def _card_diag(d) -> html.Section:
    return html.Section(className="panel diag", children=[
        html.Div(className="panel-head", children=[
            html.Div([html.Span(f"PRESSÃO {d.pressao:.0f}/100 · {d.zona.upper()}", className="mono muted"),
                      html.H3(d.bairro), html.P(d.comunidades or d.zona, className="sub")]),
            html.Div(f"{d.pressao:.0f}", className="anel grande", style={"--p": f"{d.pressao:.0f}"}),
        ]),
        html.Div([html.Span("ASSINATURA ", className="mono muted"), html.Span(d.assinatura, className="chip-ql forte")],
                 style={"margin": "4px 0 8px"}),
        html.P(d.resumo, className="diag-resumo"),
        html.Div(className="acoes", children=[_acao(a) for a in d.acoes[:5]]),
        html.Details([html.Summary(f"ver mais {len(d.acoes) - 5} ações", className="mono teal"),
                      html.Div(className="acoes", children=[_acao(a) for a in d.acoes[5:]])],
                     className="mais") if len(d.acoes) > 5 else html.Span(),
    ])


def _acao(a) -> html.Div:
    return html.Div(className="acao", children=[
        html.Div(className="acao-top", children=[
            html.Span(f"{EIXO_ICO.get(a.eixo, '•')} {a.eixo}", className="eixo"),
            html.Span(a.prioridade.upper(), className=f"prio prio-{a.prioridade.lower()}")]),
        html.B(a.acao),
        html.Small(a.justificativa),
        html.Small(["◷ Indicador: ", a.indicador], className="mono indicador"),
    ])


@app.callback(Output("conclusao-tabela", "children"), Output("diag-cards", "children"),
              Input("f-zona", "value"), Input("f-bairro", "value"), Input("periodo", "children"))
@memo(ignorar_ultimo=True)
def atualizar_diagnostico(zona, bairro, _):
    res = _resumo_f(zona, bairro)
    ds = diagnostico.diagnosticar(estado.resumo, estado.fichas,
                                  bairros=bairro or (list(res["bairro"]) if zona else None), top=4)
    if zona and not bairro:
        ds = ds[:4]
    return _conclusao_tabela(res), [_card_diag(d) for d in ds]


SAIDAS_G = ("volume", "cubo", "faixa", "tend", "ql", "adol", "sankey")


FILTROS_IN = [Input("f-zona", "value"), Input("f-bairro", "value"), Input("f-faixa", "value"),
              Input("f-crime", "value"), Input("periodo", "children")]


# Bloco 1 — topo (hero, mini-cards, tabela, pulso): aparece primeiro
@app.callback(
    [Output("g-nuvem", "figure"), Output("hero-titulo", "children"), Output("hero-n", "children"),
     Output("m-jovens", "children"), Output("m-jovens-sub", "children"), Output("m-risco", "children"),
     Output("hero-desc", "children"),
     Output("g-mini-adol", "figure"), Output("mini-adol-txt", "children"),
     Output("g-mini-alerta", "figure"), Output("mini-alerta-txt", "children"),
     Output("tabela-territorios", "children"),
     Output("g-pulso", "figure"), Output("st-reg", "children"), Output("st-pri", "children"),
     Output("st-adol", "children")], *FILTROS_IN)
@memo(ignorar_ultimo=True)
def atualizar_topo(zona, bairro, faixa, crime, _):
    f = _filtrados(zona, bairro, faixa, crime)
    res = _resumo_f(zona, bairro)
    sim = simular_impacto(f) if not f.empty else pd.DataFrame()
    n = max(len(f), 1)
    jov = (f["idade"] < 25).mean() if len(f) else 0
    jov_all = (estado.fichas["idade"] < 25).mean()
    var = {c: (res[c].sum() - res[f"{col}_ant"].sum()) / res[f"{col}_ant"].sum()
           for c, col in charts.CRIMES.items() if res[f"{col}_ant"].sum() > 30}
    sobe = max(var, key=var.get) if var else "Roubo"
    f_alerta = f[f["crime"] == sobe] if sobe in charts.CRIMES_IND else f
    adol = f[f["idade"] < 18]
    adol_isp = (res["aaapai"] + res["cmba"]).sum()
    pres = (res["apf"] + res["aaapai"] + res["cmp"] + res["cmba"]).sum()
    return [
        charts.nuvem_casos(f, T),
        f"Agente RAIZ · {_filtros_txt(zona, bairro, faixa, crime)}",
        f"⚇ {charts.br(len(f))}",
        f"{jov:.0%}", f"menores de 25 anos · {(jov - jov_all) * 100:+.1f} p.p. vs. capital",
        charts.br(f['risco'].mean(), 1) if len(f) else "—",
        conclusions.geral(f, res, sim)[:230] + "…",
        _mini(adol, "clique para ver só adolescentes", "Nenhum adolescente neste recorte"),
        f"{charts.br(len(adol))} adolescentes no recorte ({len(adol) / n:.0%}). ISP: {charts.br(adol_isp)} apreendidos "
        f"em 12 meses — {adol_isp / pres:.0%} das prisões." if pres else "Sem prisões no recorte.",
        _mini(f_alerta, "clique para ver só este crime", f"Nenhuma ficha de {sobe.lower()} neste recorte"),
        _texto_alerta(sobe, var.get(sobe, 0), f_alerta, crime, bairro, zona),
        _tabela(res, bairro),
        charts.passo_mensal(estado.isp, bairro or (list(res["bairro"]) if zona else None), T),
        f"{charts.br(res['total_ocorrencias'].sum() / 1000, 1)} mil", charts.br(pres),
        f"{adol_isp / pres:.0%}" if pres else "—",
    ]


# Bloco 2 — cubos 3D (mais pesados): em paralelo
@app.callback([Output("g-volume", "figure"), Output("c-volume", "children"), Output("t-volume", "children"),
               Output("g-cubo", "figure"), Output("c-cubo", "children"), Output("t-cubo", "children")], *FILTROS_IN)
@memo(ignorar_ultimo=True)
def atualizar_cubos(zona, bairro, faixa, crime, _):
    f = _filtrados(zona, bairro, faixa, crime)
    return [charts.cubo_volume(f, T), bloco_conclusao(conclusions.volume(f)), insights.manchete_volume(f),
            charts.cubo_risco(f, T), bloco_conclusao(conclusions.cubo(f)), insights.manchete_cubo(f)]


# Bloco 3 — análises 2D (cada uma com manchete = conclusão)
@app.callback([Output(f"g-{g}", "figure") for g in ("faixa", "tend", "adol", "sankey")]
              + [Output(f"c-{g}", "children") for g in ("faixa", "tend", "adol", "sankey")]
              + [Output(f"t-{g}", "children") for g in ("faixa", "tend", "adol", "sankey")], *FILTROS_IN)
@memo(ignorar_ultimo=True)
def atualizar_2d(zona, bairro, faixa, crime, _):
    f = _filtrados(zona, bairro, faixa, crime)
    res = _resumo_f(zona, bairro)
    g_tend, m_tend = insights.variacao_crimes(res, T)
    g_adol, m_adol = insights.adolescentes_taxa(res, estado.resumo, T)
    g_sk, m_sk = insights.sankey_status(f, T)
    figs = [charts.heatmap_faixa_crime(f, T), g_tend, g_adol, g_sk]
    concl = [conclusions.faixa_crime(f), conclusions.tendencia(estado.isp, res),
             conclusions.adolescentes(res), conclusions.sankey(f)]
    return figs + [bloco_conclusao(c) for c in concl] + [insights.manchete_faixa(f), m_tend, m_adol, m_sk]


@app.callback(Output("g-ql", "figure"), Output("c-ql", "children"), Output("t-ql", "children"),
              Input("ql-crime", "value"), *FILTROS_IN)
@memo(ignorar_ultimo=True)
def atualizar_ql(crime_ql, zona, bairro, faixa, crime, _):
    res = _resumo_f(zona, None if (bairro and len(bairro) == 1) else bairro)  # 1 bairro só: mostra a cidade p/ comparar
    fig, m = insights.ranking_crime(res if len(res) > 1 else estado.resumo, crime_ql or "Tráfico de drogas", T)
    return fig, bloco_conclusao(conclusions.ql_bairros(res if len(res) > 1 else estado.resumo)), m


@app.callback(Output("g-sim", "figure"), Output("g-sim-curva", "figure"), Output("c-sim", "children"),
              Output("t-sim", "children"), Output("sim-historia", "children"),
              Input("f-zona", "value"), Input("f-bairro", "value"), Input("f-faixa", "value"),
              Input("f-crime", "value"), Input("s-custo", "value"), Input("s-pena", "value"), Input("s-orc", "value"))
@memo(ignorar_ultimo=False)
def simulador(zona, bairro, faixa, crime, custo, pena, orc):
    config.CUSTO_PRESO_MES, config.MESES_PENA_MEDIA = float(custo), float(pena)
    sim = simular_impacto(_filtrados(zona, bairro, faixa, crime))
    if sim.empty:
        vazio = charts.vazio(T, "Nenhum caso com esses filtros", 460)
        return vazio, vazio, "Sem casos no recorte.", "Sem casos no recorte", []
    s = insights.alocar(sim, float(orc) * 1e6)
    h = insights.historia(s)
    passos = [("INVESTIMENTO", f"R$ {charts.br(h['investimento'] / 1e6, 1)} mi", ""),
              ("PESSOAS ATENDIDAS", charts.br(h["pessoas"]), ""),
              ("REINCIDÊNCIAS EVITADAS", charts.br(h["evitadas"]), f"{h['pct_potencial']:.0%} do potencial"),
              ("CUSTO PRISIONAL EVITADO", f"R$ {charts.br(h['economia'] / 1e6, 1)} mi", ""),
              ("SALDO FISCAL", f"{'+' if h['saldo'] >= 0 else '−'}R$ {charts.br(abs(h['saldo']) / 1e6, 1)} mi",
               "positivo" if h["saldo"] >= 0 else "negativo")]
    hist = []
    for i, (rot, val, sub) in enumerate(passos):
        hist.append(html.Div(className="passo" + (" saldo-pos" if sub == "positivo" else " saldo-neg" if sub == "negativo" else ""),
                             children=[html.Small(rot, className="mono muted"), html.B(val),
                                       html.Small(sub if sub not in ("positivo", "negativo") else "", className="mono")]))
        if i < len(passos) - 1:
            hist.append(html.Span("→", className="seta"))
    top = s.iloc[0]
    manchete = (f"Com R$ {charts.br(orc, 1)} mi você evita {charts.br(h['evitadas'])} reincidências "
                f"({h['pct_potencial']:.0%} do potencial) — comece por {top['programa']}, que devolve "
                f"R$ {charts.br(top['retorno_por_real'], 2)} por R$ 1")
    return (insights.retorno_por_real(s, T), insights.curva_orcamento(s, float(orc), T),
            bloco_conclusao(insights.conclusao_simulador(s, float(orc))), manchete, hist)



@app.callback(Output("pergunta", "value", allow_duplicate=True), Input({"type": "sug", "i": ALL}, "n_clicks"),
              State({"type": "sug", "i": ALL}, "children"), prevent_initial_call=True)
def sugestao(cliques, textos):
    if not any(cliques or []):
        return dash.no_update
    return textos[dash.ctx.triggered_id["i"]]


@app.callback(Output("chat-log", "children"), Output("chat", "data"), Output("pergunta", "value"),
              Output("trace", "children"), Output("fontes", "children"),
              Input("btn-perguntar", "n_clicks"), Input("pergunta", "n_submit"),
              State("pergunta", "value"), State("chat", "data"), State("chat-log", "children"),
              prevent_initial_call=True)
def perguntar(_, __, pergunta, hist, log):
    if not pergunta or not pergunta.strip():
        return (dash.no_update,) * 5
    log = (log or []) + [html.Div(pergunta, className="msg msg-user")]
    try:
        r = agent.perguntar_detalhado(pergunta, hist[-8:])
    except Exception as e:
        hora = datetime.now().strftime("%H:%M:%S")
        r = {"texto": "Agente indisponível. Configure ANTHROPIC_API_KEY no arquivo .env (ou rode `ant auth login`) "
                      "e reinicie o painel.",
             "trace": [{"hora": hora, "etapa": "Tarefa recebida", "detalhe": pergunta[:80], "status": "ok"},
                       {"hora": hora, "etapa": f"Erro: {type(e).__name__}", "detalhe": str(e)[:100], "status": "erro"}],
             "fontes": []}
    log.append(dcc.Markdown(r["texto"], className="msg msg-bot"))
    hist = hist + [{"role": "user", "content": pergunta}, {"role": "assistant", "content": r["texto"]}]
    vistos, fontes = set(), []
    for x in r["fontes"]:
        if x.doc.id not in vistos:
            vistos.add(x.doc.id)
            fontes.append(x)
    return (log, hist, "", [trace_item(t) for t in r["trace"]],
            [fonte_item(x) for x in fontes[:6]] or dash.no_update)


def _destaques(zona, bairro, faixa, crime) -> list[str]:
    f = _filtrados(zona, bairro, faixa, crime)
    res = _resumo_f(zona, bairro)
    out = []
    try:
        out.append(insights.variacao_crimes(res, T)[1] + ".")
    except Exception:
        pass
    if not f.empty:
        out.append(insights.manchete_volume(f) + ".")
        try:
            s = insights.alocar(simular_impacto(f), 3e6)
            h = insights.historia(s)
            out.append(f"Com R$ 3 mi/ano em programas sociais seriam evitadas ~{charts.br(h['evitadas'])} reincidências, "
                       f"começando por {s.iloc[0]['programa']}.")
        except Exception:
            pass
    ds = diagnostico.diagnosticar(estado.resumo, estado.fichas, bairros=bairro or None, top=1)
    if ds and ds[0].acoes:
        a = ds[0].acoes[0]
        out.append(f"Prioridade em {ds[0].bairro}: {a.acao[0].lower() + a.acao[1:]}.")
    return out[:4]


def _mensagem_wa(nome, orgao, filtros, msg) -> str:
    saud = f"Olá, {nome.split()[0]}!" if nome else "Olá!"
    linhas = [f"{saud} Segue o relatório RAIZ de tratativa" + (f" preparado para {orgao}" if orgao else "") + ".",
              f"Recorte: {filtros}.",
              "Ele traz os crimes que predominam em cada território (ISP-RJ), o perfil dos casos, "
              "o diagnóstico de melhorias e os programas sociais recomendados."]
    if msg:
        linhas.append(msg)
    linhas.append("Pode me responder aqui com dúvidas ou escrever: relatorio <bairro> para outro recorte.")
    return "\n\n".join(linhas)


@app.callback(Output("wa-texto", "children"), Output("wa-arquivo", "children"), Output("wa-modo", "children"),
              Input("dest-nome", "value"), Input("dest-orgao", "value"), Input("dest-msg", "value"),
              Input("f-zona", "value"), Input("f-bairro", "value"), Input("f-faixa", "value"), Input("f-crime", "value"))
def previa_wa(nome, orgao, msg, zona, bairro, faixa, crime):
    txt = _mensagem_wa(nome, orgao, _filtros_txt(zona, bairro, faixa, crime), msg)
    arq = f"tratativa_{nome.split()[0].lower() if nome else 'raiz'}.pdf"
    modo = dash.no_update
    return ([html.P(x) for x in txt.split("\n\n")]
            + [html.Small(datetime.now().strftime("%H:%M") + " ✓✓", className="wa-hora")], arq, modo)


@app.callback(Output("bloco-email", "style"), Output("bloco-wa", "style"), Output("prev-email", "style"),
              Output("prev-wa", "style"), Output("btn-wa", "children"), Output("wa-modo", "children", allow_duplicate=True),
              Input("canal", "value"), prevent_initial_call="initial_duplicate")
def trocar_canal(canal):
    on, off = {}, {"display": "none"}
    if canal == "whatsapp":
        modo = "∿ API WHATSAPP ATIVA" if whatsapp.configurado() else "◇ MODO WHATSAPP WEB"
        return off, on, off, on, "✆ Enviar no WhatsApp", modo
    modo = "∿ SMTP ATIVO" if email_envio.configurado() else "◇ MODO PROGRAMA DE E-MAIL"
    return on, off, on, off, "✉ Enviar por e-mail", modo


@app.callback(Output("em-de", "children"), Output("em-para", "children"), Output("em-assunto", "children"),
              Output("em-corpo", "children"), Output("em-arquivo", "children"), Output("email-ok", "children"),
              Output("email-ok", "className"),
              Input("email-para", "value"), Input("dest-nome", "value"), Input("dest-orgao", "value"),
              Input("dest-msg", "value"), Input("f-zona", "value"), Input("f-bairro", "value"),
              Input("f-faixa", "value"), Input("f-crime", "value"))
def previa_email(para, nome, orgao, msg, zona, bairro, faixa, crime):
    arq = f"tratativa_{nome.split()[0].lower() if nome else 'raiz'}.pdf"
    assunto, texto, _ = email_envio.montar(nome, orgao, _filtros_txt(zona, bairro, faixa, crime), msg,
                                           _destaques(zona, bairro, faixa, crime), arq)
    de = f"{config.SMTP_REMETENTE} <{config.SMTP_USER or 'seu-email@dominio'}>"
    if para:
        try:
            lista = email_envio.validar(para)
            ok, cls = f"✓ {len(lista)} destinatário(s)", "mono teal"
        except ValueError as e:
            lista, ok, cls = [para], f"✕ {e}", "mono alerta"
    else:
        lista, ok, cls = ["—"], "Ex.: ana.souza@rio.rj.gov.br, equipe@ong.org", "mono muted"
    blocos = []
    for parte in texto.split("\n\n"):
        if parte.startswith("Destaques:"):
            blocos.append(html.B("Destaques", className="em-sub"))
            blocos.append(html.Ul([html.Li(x[2:]) for x in parte.split("\n")[1:]]))
        elif not parte.startswith(("Anexo:", "—")):
            blocos.append(html.P(parte))
    return de, ", ".join(lista), assunto, blocos, arq, ok, cls


@app.callback(Output("wa-fone-ok", "children"), Output("wa-fone-ok", "className"),
              Input("wa-pais", "value"), Input("wa-ddd", "value"), Input("wa-numero", "value"))
def validar_fone(pais, ddd, numero):
    if not (ddd or numero):
        return "Ex.: +55 (21) 99999-8888", "mono muted"
    try:
        return "✓ " + whatsapp.montar_numero(pais, ddd, numero)[1], "mono teal"
    except ValueError as e:
        return f"✕ {e}", "mono alerta"


# abre a conversa do WhatsApp automaticamente (modo sem API)
app.clientside_callback(
    "function(link){ if(link){ if(link.startsWith('mailto:')){ window.location.href = link; } "
    "else { window.open(link, '_blank'); } } return ''; }",
    Output("wa-dummy", "data"), Input("wa-link", "data"), prevent_initial_call=True)


def _pdf_atual(zona, bairro, faixa, crime, incluir_ia, nome=None, orgao=None, msg=None):
    f = _filtrados(zona, bairro, faixa, crime)
    filtros = _filtros_txt(zona, bairro, faixa, crime)
    analise = None
    if incluir_ia:
        foco = f" O leitor é de {orgao}; priorize esse eixo." if orgao else ""
        try:
            analise = agent.perguntar(f"Escreva a análise executiva e a tratativa para o recorte: {filtros}.{foco} "
                                      f"Use as ferramentas. Máximo 350 palavras, com seções curtas e Conclusão.")
        except Exception as e:
            analise = f"(Análise do agente indisponível: {type(e).__name__})"
    dest = {"nome": (nome or "").strip(), "orgao": orgao, "mensagem": (msg or "").strip()} if nome else None
    return gerar_pdf(estado, f, filtros, analise, destinatario=dest), filtros


ESTADOS_FORM = [State("f-zona", "value"), State("f-bairro", "value"), State("f-faixa", "value"),
                State("f-crime", "value"), State("incluir-ia", "value"), State("dest-nome", "value"),
                State("dest-orgao", "value"), State("dest-msg", "value")]


def baixar_pdf(_, zona, bairro, faixa, crime, ia, nome, orgao, msg):
    try:
        pdf, _ = _pdf_atual(zona, bairro, faixa, crime, "ia" in (ia or []), nome, orgao, msg)
    except Exception as e:
        return dash.no_update, f"Falha ao gerar PDF: {e}"
    return dcc.send_file(str(pdf)), html.Span(f"✓ PDF gerado: {pdf.name}", className="teal")


# ---- trabalhos em segundo plano: gerar o PDF leva minutos em servidor fraco; a tela não pode travar
JOBS: dict = {}


def _rodar_job(jid, fn, *args):
    try:
        JOBS[jid]["resultado"] = fn(*args)
    except Exception as e:
        JOBS[jid]["resultado"] = (html.Span(f"Falha: {e}", className="alerta"), dash.no_update, dash.no_update)
    JOBS[jid]["fim"] = datetime.now()


@app.callback(Output("rel-status", "children"), Output("job-envio", "data"), Output("job-tick", "disabled"),
              Input("btn-wa", "n_clicks"), Input("btn-pdf", "n_clicks"),
              State("canal", "value"), State("email-para", "value"), State("wa-pais", "value"),
              State("wa-ddd", "value"), State("wa-numero", "value"), *ESTADOS_FORM, prevent_initial_call=True)
def iniciar_envio(_, __, canal, para, pais, ddd, num, zona, bairro, faixa, crime, ia, nome, orgao, msg):
    so_baixar = dash.ctx.triggered_id == "btn-pdf"
    # valida o destino antes de começar (resposta imediata)
    if not so_baixar:
        try:
            email_envio.validar(para) if canal == "email" else whatsapp.montar_numero(pais, ddd, num)
        except ValueError as e:
            return html.Span(f"✕ {e}", className="alerta"), dash.no_update, True
    jid = f"{datetime.now():%H%M%S%f}"
    JOBS[jid] = {"inicio": datetime.now(), "fim": None, "resultado": None,
                 "acao": "Gerando o PDF" if so_baixar else "Gerando o PDF e enviando"}
    if so_baixar:
        def tarefa():
            dl, st = baixar_pdf(None, zona, bairro, faixa, crime, ia, nome, orgao, msg)
            return st, dl, dash.no_update
        threading.Thread(target=_rodar_job, args=(jid, tarefa), daemon=True).start()
    else:
        threading.Thread(target=_rodar_job, daemon=True, args=(jid, enviar, None, canal, para, pais, ddd, num, zona,
                                                               bairro, faixa, crime, ia, nome, orgao, msg)).start()
    return html.Span(f"⏳ {JOBS[jid]['acao']}… pode continuar usando o painel.", className="muted"), jid, False


@app.callback(Output("rel-status", "children", allow_duplicate=True), Output("download-pdf", "data"),
              Output("wa-link", "data"), Output("job-tick", "disabled", allow_duplicate=True),
              Input("job-tick", "n_intervals"), State("job-envio", "data"), prevent_initial_call=True)
def acompanhar_envio(_, jid):
    job = JOBS.get(jid or "")
    if not job:
        return dash.no_update, dash.no_update, dash.no_update, True
    if job["fim"] is None:
        seg = int((datetime.now() - job["inicio"]).total_seconds())
        return (html.Span(f"⏳ {job['acao']}… {seg} s (no servidor gratuito leva de 1 a 3 min)", className="muted"),
                dash.no_update, dash.no_update, False)
    status, dl, link = job["resultado"]
    JOBS.pop(jid, None)
    return status, dl, link, True


def enviar(_, canal, para, pais, ddd, num, zona, bairro, faixa, crime, ia, nome, orgao, msg):
    if canal == "email":
        return _enviar_email(para, zona, bairro, faixa, crime, ia, nome, orgao, msg)
    try:
        numero, exibicao = whatsapp.montar_numero(pais, ddd, num)
    except ValueError as e:
        return html.Span(f"✕ {e}", className="alerta"), dash.no_update, dash.no_update
    try:
        pdf, filtros = _pdf_atual(zona, bairro, faixa, crime, "ia" in (ia or []), nome, orgao, msg)
    except Exception as e:
        return html.Span(f"Falha ao gerar PDF: {e}", className="alerta"), dash.no_update, dash.no_update
    texto = _mensagem_wa(nome, orgao, filtros, msg)
    if whatsapp.configurado():
        try:
            whatsapp.enviar_pdf(numero, pdf, texto)
            return html.Span(f"✓ Enviado para {exibicao} · {pdf.name}", className="teal"), dash.no_update, dash.no_update
        except Exception as e:
            erro = f"A API do WhatsApp recusou ({e}). Use o envio pelo WhatsApp Web abaixo."
    else:
        erro = "API do WhatsApp não configurada no .env: envio pelo WhatsApp Web."
    link = whatsapp.link_wa_me(numero, texto)
    return html.Div([
        html.Small(erro, className="muted"),
        html.Ol([html.Li(f"PDF personalizado baixado: {pdf.name}"),
                 html.Li(f"A conversa com {exibicao} abriu em outra aba com a mensagem pronta."),
                 html.Li("Lá, clique no clipe → Documento, escolha o PDF e envie.")], className="passos"),
        html.A("✆ Abrir conversa de novo", href=link, target="_blank", className="btn-teal link-wa"),
    ]), dcc.send_file(str(pdf)), link


def _enviar_email(para, zona, bairro, faixa, crime, ia, nome, orgao, msg):
    try:
        destinos = email_envio.validar(para)
    except ValueError as e:
        return html.Span(f"✕ {e}", className="alerta"), dash.no_update, dash.no_update
    try:
        pdf, filtros = _pdf_atual(zona, bairro, faixa, crime, "ia" in (ia or []), nome, orgao, msg)
    except Exception as e:
        return html.Span(f"Falha ao gerar PDF: {e}", className="alerta"), dash.no_update, dash.no_update
    assunto, texto, corpo_html = email_envio.montar(nome, orgao, filtros, (msg or "").strip(),
                                                    _destaques(zona, bairro, faixa, crime), pdf.name)
    if email_envio.configurado():
        try:
            email_envio.enviar(destinos, assunto, texto, corpo_html, pdf)
            return (html.Span(f"✓ E-mail enviado para {', '.join(destinos)} com {pdf.name} em anexo", className="teal"),
                    dash.no_update, dash.no_update)
        except Exception as e:
            erro = f"O servidor de e-mail recusou ({type(e).__name__}: {str(e)[:120]}). Use o envio manual abaixo."
    else:
        erro = "SMTP não configurado no .env: o e-mail abre no seu programa de e-mail."
    link = email_envio.link_mailto(destinos, assunto, texto)
    return html.Div([
        html.Small(erro, className="muted"),
        html.Ol([html.Li(f"PDF personalizado baixado: {pdf.name}"),
                 html.Li("Seu programa de e-mail abriu com destinatário, assunto e texto prontos."),
                 html.Li("Anexe o PDF baixado e envie.")], className="passos"),
        html.A("✉ Abrir e-mail de novo", href=link, className="btn-teal link-wa"),
    ]), dcc.send_file(str(pdf)), link


# ------------------------------------------------------------------ webhook WhatsApp
@server.get("/webhook")
def wa_verificar():
    if request.args.get("hub.verify_token") == config.WA_VERIFY_TOKEN:
        return request.args.get("hub.challenge", "")
    return "token inválido", 403


@server.post("/webhook")
def wa_receber():
    """'relatorio <bairro ou comunidade>' -> PDF · qualquer outra mensagem -> resposta do agente."""
    dados = request.get_json(silent=True) or {}
    for entry in dados.get("entry", []):
        for ch in entry.get("changes", []):
            for msg in ch.get("value", {}).get("messages", []):
                if msg.get("type") == "text":
                    threading.Thread(target=_responder_wa, args=(msg["from"], msg["text"]["body"]),
                                     daemon=True).start()
    return "ok"


def _responder_wa(numero: str, texto: str):
    try:
        t = texto.strip()
        if t.lower().startswith(("relatorio", "relatório")):
            alvo = t.split(" ", 1)[1] if " " in t else ""
            bairros = sorted(agent.indice().entender(alvo).get("bairro", set())) if alvo else []
            f = pipeline.filtrar(estado.fichas, bairros=bairros or None)
            whatsapp.enviar_texto(numero, f"Gerando relatório de {', '.join(bairros) or 'toda a capital'}…")
            pdf = gerar_pdf(estado, f, ", ".join(bairros) or "Toda a capital")
            whatsapp.enviar_pdf(numero, pdf, "Relatório de tratativa · RAIZ")
        else:
            whatsapp.enviar_texto(numero, agent.perguntar(t + "\n(Responda em até 900 caracteres, texto simples.)"))
    except Exception as e:
        print(f"[webhook] erro ao responder final {numero[-4:]}: {e}")


threading.Thread(target=_aquecer, daemon=True).start()


if __name__ == "__main__":
    # DEV=1 -> recarrega a página sozinho quando o código muda
    # JS minificado (rápido) + servidor reinicia sozinho ao salvar o código (DEV=1); F5 para ver a mudança
    app.run(debug=False, use_reloader=os.getenv("DEV") == "1", threaded=True,
            host="127.0.0.1", port=int(os.getenv("PORT", "8050")))
