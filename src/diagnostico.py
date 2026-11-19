"""Diagnóstico de melhorias por território.

Para cada bairro/delegacia cruza:
  * o crime "assinatura" e o volume (ISP-RJ real, 12 meses) e a tendência;
  * a proporção real de adolescentes entre os presos/apreendidos;
  * o perfil social das fichas daquele território (escola, trabalho, renda, drogas).
e devolve ações ESTRUTURAIS (não só policiais), cada uma com eixo, justificativa
numérica, prioridade e indicador de acompanhamento.

As regras são transparentes e editáveis (lista REGRAS abaixo).
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src.charts import br
from src.isp_loader import CRIMES

EIXOS = ["Educação", "Trabalho e renda", "Urbanismo", "Saúde", "Proteção social", "Segurança e justiça"]


@dataclass
class Acao:
    eixo: str
    acao: str
    justificativa: str
    prioridade: str  # Alta | Média
    indicador: str


@dataclass
class Diagnostico:
    bairro: str
    zona: str
    comunidades: str
    pressao: float  # 0-100
    assinatura: str
    resumo: str
    acoes: list[Acao]


def _ctx(r: pd.Series, fichas: pd.DataFrame, cidade: dict) -> dict:
    f = fichas[fichas["bairro"] == r["bairro"]]
    ant = sum(r[f"{c}_ant"] for c in CRIMES.values())
    ql = lambda c: float(r.get(f"QL_{c}") or 0) if pd.notna(r.get(f"QL_{c}")) else 0.0
    var = lambda c: float(r[f"var_{c}"]) if pd.notna(r[f"var_{c}"]) else 0.0
    return dict(
        r=r, f=f, n=len(f), ql=ql, var=var,
        var_total=(r["total_ocorrencias"] - ant) / ant if ant else 0,
        adol=float(r["pct_adolescentes"]),
        adol_cid=cidade["adol"],
        fora_escola=float((~f["estuda"]).mean()) if len(f) else 0,
        jovens_fora=float(((f["idade"] < 25) & ~f["estuda"] & (f["escolaridade"] != "Médio completo")).mean()) if len(f) else 0,
        sem_trab=float(f["trabalho"].isin(["Desempregado", "Não trabalha"]).mean()) if len(f) else 0,
        renda=float(f["renda_familiar_pc"].median()) if len(f) else 0,
        drogas=float(f["uso_substancia"].mean()) if len(f) else 0,
        arma=float(f["arma"].mean()) if len(f) else 0,
        jovens=float((f["idade"] < 25).mean()) if len(f) else 0,
        filhos=float(((f["filhos"] > 0) & (f["renda_familiar_pc"] < 800)).mean()) if len(f) else 0,
    )


def _pct(x: float) -> str:
    return f"{x:.0%}"


def _regras(c: dict) -> list[Acao]:
    r, ql, var = c["r"], c["ql"], c["var"]
    A: list[Acao] = []
    pr = lambda cond: "Alta" if cond else "Média"

    # ---------------- ROUBO
    if ql("Roubo") >= 1.15 or (r["Roubo"] >= 3000):
        A.append(Acao("Educação", "Escolas em tempo integral e EJA noturna nas áreas de maior roubo; busca ativa de quem saiu da escola",
                      f"Roubo {br(ql('Roubo'), 1)}× a média da cidade ({br(r['Roubo'])} registros); "
                      f"{_pct(c['jovens_fora'])} dos jovens fichados estão fora da escola sem o médio completo.",
                      pr(c["jovens_fora"] > 0.35 or ql("Roubo") > 1.5), "Taxa de abandono escolar e matrículas em EJA no território"))
        A.append(Acao("Trabalho e renda", "Primeiro emprego e qualificação profissional para jovens de 16 a 24 anos, com bolsa",
                      f"{_pct(c['sem_trab'])} dos fichados sem trabalho; {_pct(c['jovens'])} têm menos de 25 anos.",
                      pr(c["sem_trab"] > 0.45), "Jovens do território empregados em 6 e 12 meses"))
        if r["Roubo em coletivo"] > 150 or r["Roubo a transeunte"] > 800:
            A.append(Acao("Urbanismo", "Iluminação LED, câmeras e poda nos corredores de ônibus e pontos com mais roubo a pedestre",
                          f"{br(r['Roubo a transeunte'])} roubos a transeunte e {br(r['Roubo em coletivo'])} em coletivo em 12 meses.",
                          pr(var("Roubo") > 0), "Roubos a transeunte e em coletivo por mês nos trechos tratados"))
        if r["Roubo de celular"] > 500:
            A.append(Acao("Segurança e justiça", "Combate à receptação: bloqueio de IMEI integrado com operadoras e fiscalização de revenda de celulares",
                          f"{br(r['Roubo de celular'])} roubos de celular: o mercado de revenda financia o crime.",
                          "Média", "Celulares recuperados e pontos de receptação fechados"))
    # ---------------- FURTO
    if ql("Furto") >= 1.2:
        A.append(Acao("Urbanismo", "Ordenamento urbano em áreas comerciais e de grande circulação: iluminação, fiscalização e zeladoria",
                      f"Furto {br(ql('Furto'), 1)}× a média ({br(r['Furto'])} registros).",
                      pr(var("Furto") > 0.05), "Furtos por mês nas áreas tratadas"))
        A.append(Acao("Proteção social", "Abordagem social e acolhimento da população em situação de rua (CREAS e Centro POP)",
                      "Furto de pequeno valor é muito associado a vulnerabilidade extrema e uso de drogas.",
                      "Média", "Pessoas acolhidas e encaminhadas"))
    # ---------------- TRÁFICO
    if ql("Tráfico de drogas") >= 1.2:
        A.append(Acao("Educação", "Escola aberta à noite e nos fins de semana com esporte, cultura e tecnologia (ocupar o horário do recrutamento)",
                      f"Tráfico {br(ql('Tráfico de drogas'), 1)}× a média da cidade; {_pct(c['adol'])} das prisões são de adolescentes.",
                      "Alta", "Jovens inscritos e frequência nas atividades"))
        A.append(Acao("Trabalho e renda", "Programa de saída do tráfico: bolsa-estágio de 12 meses com remuneração competitiva e mentoria",
                      "O 'salário' do varejo de drogas precisa de uma alternativa concreta de renda.",
                      "Alta", "Participantes sem nova apreensão em 12 meses"))
        if r["comunidades"]:
          A.append(Acao("Urbanismo", "Urbanização da comunidade: saneamento, acesso viário, iluminação e regularização fundiária",
                        f"Comunidades de referência: {r['comunidades']}. A presença do Estado reduz o controle territorial armado.",
                        "Média", "Domicílios com saneamento e vias iluminadas"))
    # ---------------- HOMICÍDIO
    if ql("Homicídio (CVLI)") >= 1.2:
        A.append(Acao("Segurança e justiça", "Dissuasão focada e mediação de conflitos: identificar o pequeno grupo que concentra a violência letal",
                      f"Homicídios {br(ql('Homicídio (CVLI)'), 1)}× a média ({br(r['Homicídio (CVLI)'])} mortes violentas em 12 meses); "
                      f"{_pct(c['arma'])} dos fichados portavam arma.",
                      "Alta", "Mortes violentas por trimestre"))
        A.append(Acao("Saúde", "Atendimento a vítimas e familiares e programa hospitalar de prevenção de retaliação",
                      "Vítimas de violência têm alto risco de reincidir como vítima ou autor.",
                      "Média", "Reinternações por agressão"))
    # ---------------- VIOLÊNCIA DOMÉSTICA / SEXUAL
    if max(ql("Lesão corporal"), ql("Ameaça"), ql("Estupro")) >= 1.2:
        A.append(Acao("Proteção social", "Rede de proteção à mulher: atendimento especializado (DEAM ou núcleo), casa abrigo e grupos reflexivos para autores",
                      f"Lesão corporal {br(ql('Lesão corporal'), 1)}×, ameaça {br(ql('Ameaça'), 1)}× e estupro {br(ql('Estupro'), 1)}× a média da cidade.",
                      pr(max(ql("Estupro"), ql("Lesão corporal")) > 1.4), "Medidas protetivas concedidas e reincidência dos autores"))
        A.append(Acao("Educação", "Educação para igualdade de gênero e prevenção da violência nas escolas do território",
                      "A prevenção primária começa antes da primeira agressão.", "Média", "Escolas com o programa implantado"))
    # ---------------- ESTELIONATO
    if ql("Estelionato") >= 1.2:
        A.append(Acao("Educação", "Letramento digital antigolpe para idosos e comerciantes, em parceria com bancos e operadoras",
                      f"Estelionato {br(ql('Estelionato'), 1)}× a média ({br(r['Estelionato'])} registros).",
                      pr(var("Estelionato") > 0.1), "Registros de estelionato por mês"))
    # ---------------- DROGAS / SAÚDE
    if ql("Posse de drogas") >= 1.3 or c["drogas"] > 0.4:
        A.append(Acao("Saúde", "CAPS AD 24h e equipes de consultório na rua com redução de danos",
                      f"Posse de drogas {br(ql('Posse de drogas'), 1)}× a média; {_pct(c['drogas'])} dos fichados relatam uso.",
                      "Média", "Pessoas em acompanhamento no CAPS AD"))
    # ---------------- ADOLESCENTES / RENDA (perfil das fichas)
    if c["adol"] > c["adol_cid"] * 1.15:
        A.append(Acao("Proteção social", "Renda Protetiva Familiar + acompanhamento no CRAS/CREAS para famílias de adolescentes apreendidos",
                      f"{_pct(c['adol'])} das prisões aqui são de adolescentes (cidade: {_pct(c['adol_cid'])}).",
                      "Alta", "Adolescentes reincidentes em 12 meses"))
    if c["renda"] and c["renda"] < 700:
        A.append(Acao("Trabalho e renda", "CRAS volante e busca ativa para inscrição no CadÚnico e em programas de transferência de renda",
                      f"Renda familiar per capita mediana dos fichados: R$ {br(c['renda'])}.",
                      pr(c["renda"] < 500), "Famílias incluídas no CadÚnico"))
    if c["filhos"] > 0.25:
        A.append(Acao("Educação", "Creche e primeira infância prioritária para filhos de pessoas presas ou acompanhadas",
                      f"{_pct(c['filhos'])} dos fichados têm filhos e renda baixa: risco de o ciclo se repetir.",
                      "Média", "Crianças matriculadas em creche"))
    if c["var_total"] > 0.08:
        A.insert(0, Acao("Segurança e justiça", "Gabinete de crise territorial: reunião mensal entre segurança, educação, assistência e saúde",
                         f"Registros totais subiram {c['var_total']:+.0%} em 12 meses.", "Alta", "Variação mensal de registros"))
    if not A:
        A.append(Acao("Proteção social", "Manter a rede atual e monitorar: nenhum crime acima de 1,15× a média da cidade",
                      "O território está abaixo ou na média da cidade em todos os indicadores.", "Média", "Monitoramento trimestral"))
    ordem = {"Alta": 0, "Média": 1}
    return sorted(A, key=lambda a: ordem[a.prioridade])[:9]


def diagnosticar(resumo: pd.DataFrame, fichas: pd.DataFrame, bairros: list[str] | None = None,
                 top: int = 6) -> list[Diagnostico]:
    total_pres = (resumo["apf"] + resumo["aaapai"] + resumo["cmp"] + resumo["cmba"]).sum()
    cidade = {"adol": float((resumo["aaapai"] + resumo["cmba"]).sum() / total_pres) if total_pres else 0}
    risco_b = fichas.groupby("bairro")["risco"].mean()
    r = resumo.copy()
    vol = r["total_ocorrencias"] / r["total_ocorrencias"].max()
    viol = (r["Homicídio (CVLI)"] + r["Roubo"] * 0.2) / (r["Homicídio (CVLI)"] + r["Roubo"] * 0.2).max()
    r["pressao"] = (35 * vol + 30 * viol + 20 * r["pct_adolescentes"] / r["pct_adolescentes"].max()
                    + 15 * r["bairro"].map(risco_b).fillna(30) / 60).round(0)
    if bairros:
        r = r[r["bairro"].isin(bairros)]
    r = r.sort_values("pressao", ascending=False).head(top if not bairros else len(r))
    saida = []
    for _, x in r.iterrows():
        c = _ctx(x, fichas, cidade)
        acoes = _regras(c)
        eixos = sorted({a.eixo for a in acoes if a.prioridade == "Alta"}) or sorted({a.eixo for a in acoes})
        saida.append(Diagnostico(
            bairro=x["bairro"], zona=x["zona"], comunidades=x["comunidades"], pressao=float(x["pressao"]),
            assinatura=f"{x['crime_caracteristico']} ({br(x['ql_caracteristico'], 1)}×)",
            resumo=(f"{x['bairro']} tem {br(x['total_ocorrencias'])} registros em 12 meses ({c['var_total']:+.0%}); o crime "
                    f"característico é {x['crime_caracteristico'].lower()} e {_pct(c['adol'])} das prisões são de "
                    f"adolescentes. Prioridade de investimento: {', '.join(eixos).lower()}."),
            acoes=acoes,
        ))
    return saida


def texto(d: Diagnostico) -> str:
    linhas = [f"DIAGNÓSTICO — {d.bairro} ({d.zona}) · pressão {d.pressao:.0f}/100 · assinatura {d.assinatura}", d.resumo]
    for a in d.acoes:
        linhas.append(f"[{a.prioridade}] {a.eixo}: {a.acao}. Por quê: {a.justificativa} Indicador: {a.indicador}.")
    return "\n".join(linhas)
