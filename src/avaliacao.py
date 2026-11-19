"""Avaliação de qualidade: RAG (recuperação) e Agente (respostas finais).

    python -m src.avaliacao            # só RAG (grátis, ~10 s)
    python -m src.avaliacao --agente   # RAG + agente (usa a cota do Gemini: ~10 perguntas)

RAG — perguntas geradas automaticamente com GABARITO conhecido (sabemos qual
documento é o certo), em 5 categorias, incluindo erros de digitação e sinônimos:
  território · programa social · perfil (faixa x crime) · ficha por nome · ficha por atributos
Métricas: Hit@1, Hit@5, MRR@10, Precisão@5 e acerto de entidades (bairro/comunidade).
Assertividade do RAG (0-100) = média, entre categorias, de Hit@5 (Precisão@5 na
categoria de atributos). Também mede cada recuperador isolado, para provar o ganho do híbrido.

Agente — perguntas cujas respostas certas são calculadas dos dados (ISP real,
catálogo, diagnóstico). Acurácia (0-100) = % de respostas corretas.
"""
from __future__ import annotations

import json
import random
import re
import sys
import time
from datetime import datetime

import numpy as np

import config
from src import pipeline
from src.rag import Indice, documentos, sem_acento

ARQ = config.DATA_DIR / "avaliacao.json"  # versionado
MODOS = ["hibrido", "palavras", "caracteres", "semântico"]

PROGRAMAS_Q = {
    "P1": ["renda para a família de adolescente que roubou", "transferência de renda para mãe de menor apreendido por furto"],
    "P2": ["vaga de aprendiz para jovem egresso", "lei da aprendizagem para adolescentes de 16 anos"],
    "P3": ["como tirar jovens do tráfico", "alternativa de renda para radinho e vapor da boca de fumo"],
    "P4": ["jovem que largou a escola voltar a estudar", "busca ativa escolar e EJA"],
    "P5": ["curso profissionalizante para desempregado que furtou", "qualificação e trabalho para quem rouba por falta de emprego"],
    "P6": ["agressor de mulher violência doméstica", "grupo reflexivo para autor de lesão corporal contra companheira"],
    "P7": ["dependente químico usuário de crack", "tratamento para uso de drogas CAPS"],
    "P8": ["preso com muitas passagens saindo da cadeia", "apoio a egresso do sistema prisional reincidente"],
    "P9": ["reduzir homicídios e disputa armada", "jovens armados envolvidos em execuções"],
    "P10": ["golpe do pix e whatsapp clonado", "autores de estelionato digital"],
    "P11": ["filhos pequenos de pessoas presas", "creche para crianças de famílias de presos"],
}
CRIME_SIN = {"Roubo": "assalto", "Furto": "furto", "Tráfico de drogas": "boca de fumo", "Posse de drogas": "uso de droga",
             "Homicídio (CVLI)": "assassinato", "Lesão corporal": "agressão", "Estelionato": "golpe", "Ameaça": "ameaça"}
FAIXA_SIN = {"12-17": "adolescentes", "18-24": "jovens de 18 a 24 anos", "25-29": "jovens adultos de 25 a 29",
             "30-44": "adultos de 30 a 44 anos", "45-59": "pessoas de 45 a 59 anos", "60+": "idosos"}


def _typo(t: str, rng: random.Random) -> str:
    """Erro de digitação realista: remove uma letra ou troca duas vizinhas."""
    if len(t) < 5:
        return t
    i = rng.randrange(1, len(t) - 2)
    return t[:i] + t[i + 1:] if rng.random() < 0.5 else t[:i] + t[i + 1] + t[i] + t[i + 2:]


def gerar_perguntas(fichas, resumo, seed: int = 7) -> list[dict]:
    rng = random.Random(seed)
    Q: list[dict] = []
    for _, r in resumo.iterrows():
        alvo = f"DP{int(r['cisp'])}"
        principal = r["bairro"].split("/")[0].strip()
        Q.append({"cat": "território", "q": f"como está a criminalidade em {principal}", "rel": {alvo}, "bairro": r["bairro"]})
        Q.append({"cat": "território", "q": f"crimes registrados em {_typo(sem_acento(principal), rng)}", "rel": {alvo},
                  "bairro": r["bairro"]})
        for com in [c.strip() for c in str(r["comunidades"]).split(",") if c.strip()][:2]:
            Q.append({"cat": "território", "q": f"situação da violência na {com}", "rel": {alvo}, "bairro": r["bairro"]})
    for cod, qs in PROGRAMAS_Q.items():
        for q in qs:
            Q.append({"cat": "programa", "q": f"programa social para {q}", "rel": {cod}})
    for (fx, cr), g in fichas.groupby(["faixa_etaria", "crime"]):
        if len(g) >= 15:
            Q.append({"cat": "perfil", "q": f"perfil dos {FAIXA_SIN[fx.split(' ')[0]]} presos por {CRIME_SIN[cr]}",
                      "rel": {f"INS-{fx[:5]}-{cr[:6]}"}})
    amostra = fichas.sample(80, random_state=seed)
    for r in amostra.itertuples():
        nome = r.nome.replace(" (fictício)", "")
        Q.append({"cat": "ficha (nome)", "q": nome if rng.random() < 0.5 else _typo(nome, rng), "rel": {r.id}})
    for r in fichas.sample(60, random_state=seed + 1).itertuples():
        rel = set(fichas[(fichas["crime"] == r.crime) & (fichas["bairro"] == r.bairro) &
                         (fichas["faixa_etaria"] == r.faixa_etaria)]["id"])
        Q.append({"cat": "ficha (atributos)", "q": f"{CRIME_SIN[r.crime]} {FAIXA_SIN[r.faixa_etaria.split(' ')[0]]} "
                                                   f"em {r.bairro.split('/')[0].strip()}", "rel": rel, "precisao": True})
    return Q


def _metricas(idx: Indice, Q: list[dict], modo: str) -> dict:
    por_cat: dict[str, list] = {}
    ent_ok = ent_tot = 0
    for q in Q:
        res = [r.doc.id for r in idx.buscar(q["q"], k=10, modo=modo)]
        hits = [i for i, d in enumerate(res) if d in q["rel"]]
        m = {"hit1": float(bool(hits) and hits[0] == 0), "hit5": float(bool(hits) and hits[0] < 5),
             "mrr": 1 / (hits[0] + 1) if hits else 0.0,
             "p5": sum(1 for d in res[:5] if d in q["rel"]) / 5}
        por_cat.setdefault(q["cat"], []).append(m)
        if modo == "hibrido" and "bairro" in q:
            ent_tot += 1
            ent_ok += q["bairro"] in idx.entender(q["q"]).get("bairro", set())
    cats = {}
    for c, ms in por_cat.items():
        cats[c] = {k: round(100 * float(np.mean([m[k] for m in ms])), 1) for k in ("hit1", "hit5", "mrr", "p5")}
        cats[c]["n"] = len(ms)
        cats[c]["score"] = cats[c]["p5"] if c == "ficha (atributos)" else cats[c]["hit5"]
    out = {"categorias": cats, "assertividade": round(float(np.mean([v["score"] for v in cats.values()])), 1)}
    if ent_tot:
        out["entidades"] = round(100 * ent_ok / ent_tot, 1)
    return out


def avaliar_rag() -> dict:
    e = pipeline.carregar()
    idx = Indice(documentos(e.fichas, e.resumo), e.resumo)
    Q = gerar_perguntas(e.fichas, e.resumo)
    t = time.time()
    res = {m: _metricas(idx, Q, m) for m in MODOS}
    lat = (time.time() - t) / (len(Q) * len(MODOS)) * 1000
    return {"perguntas": len(Q), "latencia_ms": round(lat, 1), "modos": res,
            "assertividade": res["hibrido"]["assertividade"], "entidades": res["hibrido"].get("entidades")}


# ------------------------------------------------------------------ agente
def perguntas_agente() -> list[dict]:
    from src import diagnostico
    e = pipeline.carregar()
    r = e.resumo
    top = lambda c: r.dropna(subset=[f"QL_{c}"]).sort_values(f"QL_{c}", ascending=False).iloc[0]["bairro"].split("/")[0].strip()
    bonsu = r[r["bairro"].str.startswith("Bonsucesso")].iloc[0]
    copa = r[r["bairro"] == "Copacabana"].iloc[0]
    cg = r[r["bairro"] == "Campo Grande"].iloc[0]
    d_mad = diagnostico.diagnosticar(r, e.fichas, bairros=[b for b in r["bairro"] if b.startswith("Madureira")])[0]
    edu = next((a.acao for a in d_mad.acoes if a.eixo == "Educação"), "")
    return [
        {"q": "Qual bairro do Rio tem o tráfico de drogas mais acima da média da cidade?", "esp": [top("Tráfico de drogas")]},
        {"q": "Qual bairro tem os homicídios (CVLI) mais acima da média da cidade?", "esp": [top("Homicídio (CVLI)")]},
        {"q": "Em qual bairro o roubo está mais acima da média da cidade?", "esp": [top("Roubo")]},
        {"q": "Qual bairro tem o estelionato mais acima da média da cidade?", "esp": [top("Estelionato")]},
        {"q": "Qual é o crime mais registrado em Copacabana nos últimos 12 meses?", "esp": [copa["crime_mais_volumoso"]]},
        {"q": "Qual é o crime mais registrado em Campo Grande nos últimos 12 meses?", "esp": [cg["crime_mais_volumoso"]]},
        {"q": "Quantos adolescentes foram apreendidos na área da Maré (Bonsucesso/Ramos) nos últimos 12 meses?",
         "num": float(bonsu["aaapai"] + bonsu["cmba"])},
        {"q": "Qual programa do catálogo é indicado para autores de violência doméstica?", "esp": ["Grupos Reflexivos"]},
        {"q": "Qual programa do catálogo atende jovens que trabalham no varejo de drogas?", "esp": ["Rota de Saída"]},
        {"q": "Qual ação de Educação o diagnóstico recomenda para Madureira?",
         "esp": [w for w in ["integral", "noite"] if w in sem_acento(edu)][:1] or [edu[:20]]},
    ]


def _correta(resp: str, item: dict) -> bool:
    t = sem_acento(resp)
    if "num" in item:
        nums = [float(x.replace(".", "").replace(",", ".")) for x in re.findall(r"\d[\d.,]*", resp) if x.strip(".,")]
        return any(abs(n - item["num"]) <= max(1, 0.03 * item["num"]) for n in nums)
    return all(sem_acento(e.split("(")[0].strip()) in t for e in item["esp"])


def avaliar_agente(pausa: float = 4.0) -> dict:
    from src import agent
    linhas, ok = [], 0
    for item in perguntas_agente():
        t = time.time()
        try:
            r = agent.perguntar_detalhado(item["q"])
            certo = _correta(r["texto"], item)
            ferramentas = [x["etapa"] for x in r["trace"] if x["etapa"] not in ("Tarefa recebida", "Resposta gerada")
                           and "indisponível" not in x["etapa"]]
            linhas.append({"pergunta": item["q"], "esperado": item.get("esp") or item.get("num"), "correta": certo,
                           "modelo": r.get("modelo"), "tokens": r.get("tokens", 0), "ferramentas": ferramentas,
                           "segundos": round(time.time() - t, 1), "resposta": r["texto"][:300]})
            ok += certo
        except Exception as e:
            linhas.append({"pergunta": item["q"], "correta": False, "erro": f"{type(e).__name__}: {str(e)[:120]}"})
        time.sleep(pausa)
    validas = [l for l in linhas if "erro" not in l]
    return {"acuracia": round(100 * ok / len(linhas), 1), "perguntas": len(linhas),
            "respondidas": len(validas),
            "tokens_medio": round(float(np.mean([l["tokens"] for l in validas])) if validas else 0),
            "segundos_medio": round(float(np.mean([l["segundos"] for l in validas])) if validas else 0, 1),
            "usou_ferramenta_pct": round(100 * np.mean([bool(l["ferramentas"]) for l in validas]), 1) if validas else 0,
            "modelos": sorted({l["modelo"] for l in validas}), "detalhe": linhas}


def carregar() -> dict:
    return json.loads(ARQ.read_text(encoding="utf-8")) if ARQ.exists() else {}


def salvar(d: dict) -> None:
    ARQ.write_text(json.dumps(d, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def garantir_rag() -> dict:
    """Usado pelo painel: roda a avaliação do RAG se ainda não houver resultado (grátis)."""
    d = carregar()
    if "rag" not in d:
        d["rag"] = avaliar_rag()
        d["rag"]["em"] = datetime.now().isoformat(timespec="minutes")
        salvar(d)
    return d


if __name__ == "__main__":
    d = carregar()
    d["rag"] = avaliar_rag()
    d["rag"]["em"] = datetime.now().isoformat(timespec="minutes")
    print(f"\nRAG · {d['rag']['perguntas']} perguntas · {d['rag']['latencia_ms']} ms/consulta")
    for m, v in d["rag"]["modos"].items():
        print(f"  {m:11} assertividade {v['assertividade']:5.1f}/100")
    for c, v in d["rag"]["modos"]["hibrido"]["categorias"].items():
        print(f"    {c:18} n={v['n']:3}  hit@1 {v['hit1']:5.1f}  hit@5 {v['hit5']:5.1f}  MRR {v['mrr']:5.1f}  P@5 {v['p5']:5.1f}")
    print(f"  entidades reconhecidas: {d['rag']['entidades']}%")
    if "--agente" in sys.argv:
        d["agente"] = avaliar_agente(pausa=12.0)
        d["agente"]["em"] = datetime.now().isoformat(timespec="minutes")
        a = d["agente"]
        print(f"\nAGENTE · acurácia {a['acuracia']}/100 · {a['respondidas']}/{a['perguntas']} respondidas · "
              f"{a['tokens_medio']} tokens/pergunta · {a['segundos_medio']} s · modelos {a['modelos']}")
        for l in a["detalhe"]:
            print(f"  [{'OK' if l['correta'] else 'X '}] {l['pergunta'][:70]}  {l.get('erro', '')}")
    salvar(d)
