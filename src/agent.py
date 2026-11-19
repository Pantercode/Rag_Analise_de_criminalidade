"""Agente analista (LLM + ferramentas sobre o RAG e os dados).

Provedor padrão: Google Gemini (camada gratuita), com cadeia de fallback
  gemini-3.8-flash -> gemini-3.5-flash -> gemini-3.5-flash-lite
— se um modelo estiver sem cota (429) ou sobrecarregado (503), tenta o próximo.
Opcional: LLM_PROVIDER=claude usa a API da Anthropic (Tool Runner).

As ferramentas são funções Python comuns (com docstring e tipos); o SDK do
Gemini as executa automaticamente (automatic function calling).
"""
from __future__ import annotations

import json
import pickle
import threading
import time
from datetime import datetime

import config
from src import diagnostico, pipeline
from src.classifier import PROGRAMAS, simular_impacto
from src.rag import Indice, documentos

SISTEMA = """Você é um analista de segurança pública e políticas sociais da cidade do Rio de Janeiro.
Responda em português do Brasil, de forma direta, com números, em no máximo ~250 palavras.
Use poucas chamadas de ferramenta (normalmente 1 a 3).

Regras:
- Sempre consulte as ferramentas antes de afirmar números; cite a fonte (ISP-RJ real ou fichas fictícias).
- Contagens e "mais registrado" de um território: use dados_reais_bairro (ISP real), nunca as fichas.
- Os números por bairro são reais (ISP-RJ). As fichas individuais são fictícias e calibradas; nunca
  trate um nome como pessoa real.
- O objetivo é prevenção e inclusão social. Recomende SOMENTE programas do catálogo (P1 a P11), buscados com
  buscar_contexto(tipo="programa") ou diagnostico_territorio; nunca invente nomes de programas.
- Sempre feche com uma "Conclusão:" de 2-3 frases acionáveis.
- Fale de territórios sem estigmatizar moradores: o problema é a dinâmica criminal, não a comunidade.
"""

# fontes recuperadas na chamada atual (para o painel "Memory Snapshot")
# (as ferramentas podem rodar em outra thread; por isso lista global + lock por pergunta)
_fontes: list = []
MAX_TRECHO = 380  # caracteres por documento devolvido ao LLM (economia de tokens)
_lock_agente = threading.Lock()

_indice: Indice | None = None
_indice_mtime: float | None = None


_lock_indice = threading.Lock()


def indice() -> Indice:
    """Índice do RAG. Usa a cópia salva em disco quando ela corresponde à base atual do ISP."""
    global _indice, _indice_mtime
    e = pipeline.carregar()
    with _lock_indice:
        if _indice is not None and _indice_mtime == e.fonte_mtime:
            return _indice
        arq = config.PROC_DIR / f"indice_rag_v{pipeline.VERSAO}.pkl"
        if arq.exists():
            try:
                with arq.open("rb") as fh:
                    mtime, idx = pickle.load(fh)
                if mtime == e.fonte_mtime:
                    _indice, _indice_mtime = idx, mtime
                    return _indice
            except Exception:
                pass
        _indice = Indice(documentos(e.fichas, e.resumo), e.resumo)
        _indice_mtime = e.fonte_mtime
        try:
            with arq.open("wb") as fh:
                pickle.dump((_indice_mtime, _indice), fh, protocol=pickle.HIGHEST_PROTOCOL)
        except Exception:
            pass
        return _indice


def buscar_contexto(consulta: str, tipo: str = "", k: int = 5) -> str:
    """Busca semântica no RAG (fichas, bairros, programas, metodologia).

    Args:
        consulta: Texto livre, ex.: "adolescentes roubo celular Maré".
        tipo: Opcional. Um de: ficha, bairro, programa, metodologia. Vazio = todos.
        k: Quantidade de documentos (1-10). Use 3-5.
    """
    idx = indice()
    res = idx.buscar(consulta, k=max(1, min(int(k), 10)), tipo=tipo or None)
    _fontes.extend(res)
    ents = {k: sorted(v) for k, v in idx.entender(consulta).items()}
    cab = f"Entidades reconhecidas: {ents}\n\n" if ents else ""
    corpo = "\n".join(f"[{r.doc.tipo}:{r.doc.id} {r.score:.2f}] {r.doc.texto[:MAX_TRECHO]}" for r in res)
    return cab + corpo if corpo else "Nada encontrado."


def estatisticas(bairro: str = "", faixa_etaria: str = "", crime: str = "", zona: str = "") -> str:
    """PERFIL das fichas FICTÍCIAS (idade, escola, trabalho, renda, risco, programas). NÃO use para contar
    crimes ou apreensões reais de um bairro — para isso use dados_reais_bairro.

    Args:
        bairro: Parte do nome do bairro, ex.: "Bonsucesso" ou "Alemão".
        faixa_etaria: Parte da faixa, ex.: "12-17" ou "adolescente".
        crime: Parte do crime, ex.: "Roubo", "Tráfico".
        zona: "Centro", "Zona Sul", "Zona Norte" ou "Zona Oeste".
    """
    f = pipeline.carregar().fichas
    for col, val in (("bairro", bairro), ("faixa_etaria", faixa_etaria), ("crime", crime), ("zona", zona)):
        if val:
            f = f[f[col].str.contains(val, case=False, regex=False)]
    if f.empty:
        return "Nenhuma ficha com esses filtros."
    sim = simular_impacto(f)
    out = {
        "fichas": len(f),
        "idade_mediana": float(f["idade"].median()),
        "por_faixa": f["faixa_etaria"].value_counts().to_dict(),
        "por_crime": f["crime"].value_counts().to_dict(),
        "por_perfil": f["perfil"].value_counts().head(5).to_dict(),
        "nivel_risco": f["nivel_risco"].value_counts().to_dict(),
        "passagens_media": round(float(f["passagens"].mean()), 2),
        "fora_da_escola_pct": round(float((~f["estuda"]).mean() * 100), 1),
        "desempregado_pct": round(float(f["trabalho"].isin(["Desempregado", "Não trabalha"]).mean() * 100), 1),
        "renda_pc_mediana": float(f["renda_familiar_pc"].median()),
        "programa_principal": {PROGRAMAS[c].nome: int(n) for c, n in f["programa_principal"].value_counts().items()},
        "simulacao_top3": sim.head(3)[["programa", "pessoas", "custo_anual",
                                       "reincidencias_evitadas"]].round(0).to_dict("records"),
    }
    return json.dumps(out, ensure_ascii=False, default=str, separators=(",", ":"))


def ranking_bairros(crime: str, criterio: str = "ql", n: int = 5) -> str:
    """Ranking REAL (ISP-RJ, 12 meses) de bairros/delegacias para um crime.

    Args:
        crime: Um de: Roubo, Furto, Tráfico de drogas, Posse de drogas, Homicídio (CVLI), Lesão corporal,
            Estelionato, Ameaça, Estupro.
        criterio: "volume" (nº de registros) ou "ql" (quanto o crime está acima da média da cidade).
        n: Quantos bairros listar.
    """
    r = pipeline.carregar().resumo
    from src.isp_loader import CRIMES
    from src.rag import sem_acento
    crime = next((c for c in CRIMES if sem_acento(crime) in sem_acento(c) or sem_acento(c) in sem_acento(crime)), crime)
    col = crime if criterio == "volume" else f"QL_{crime}"
    if col not in r.columns:
        return f"Crime inválido. Opções: {', '.join(c for c in r.columns if c.startswith('QL_'))}"
    t = r.dropna(subset=[col]).sort_values(col, ascending=False).head(max(1, min(int(n), 10)))
    return t[["bairro", "zona", "comunidades", crime, f"QL_{crime}", f"var_{crime}"]].round(2).to_json(
        orient="records", force_ascii=False)


def consultar_ficha(id_ou_nome: str) -> str:
    """Retorna fichas (fictícias) completas por ID (ex.: F00012) ou parte do nome.

    Args:
        id_ou_nome: ID da ficha ou trecho do nome.
    """
    f = pipeline.carregar().fichas
    m = f[(f["id"] == id_ou_nome.upper()) | f["nome"].str.contains(id_ou_nome, case=False, regex=False)].head(5)
    if m.empty:
        return "Nenhuma ficha encontrada."
    m = m.assign(programas=m["programas"].map(lambda cs: [PROGRAMAS[c].nome for c in cs]))
    cols = ["id", "nome", "idade", "bairro", "crime", "passagens", "perfil", "risco", "programas"]
    return m.head(3)[cols].to_json(orient="records", force_ascii=False)


def diagnostico_territorio(bairro_ou_comunidade: str = "", top: int = 3) -> str:
    """Diagnóstico de melhorias estruturais (educação, trabalho, urbanismo, saúde, proteção, segurança)
    para um bairro/comunidade, com justificativa numérica, prioridade e indicador. Vazio = territórios
    de maior pressão da cidade.

    Args:
        bairro_ou_comunidade: Ex.: "Maré", "Cidade de Deus", "Copacabana". Vazio para o ranking.
        top: Quantos territórios quando vazio (1-6).
    """
    e = pipeline.carregar()
    bairros = None
    if bairro_ou_comunidade:
        bairros = sorted(indice().entender(bairro_ou_comunidade).get("bairro", set())) or [
            b for b in e.resumo["bairro"] if bairro_ou_comunidade.lower() in b.lower()]
        if not bairros:
            return "Território não reconhecido. Tente o nome do bairro ou da comunidade."
    ds = diagnostico.diagnosticar(e.resumo, e.fichas, bairros=(bairros or [])[:3] or None, top=max(1, min(int(top), 3)))
    for d in ds:
        d.acoes = d.acoes[:5]
    return "\n\n".join(diagnostico.texto(d) for d in ds)


def dados_reais_bairro(bairro_ou_comunidade: str) -> str:
    """Números REAIS do ISP-RJ (últimos 12 meses) de um bairro/comunidade: registros por crime, crime mais
    registrado, crimes acima da média da cidade, adolescentes apreendidos, presos e variação anual.
    Use para qualquer pergunta de contagem/quantidade/'mais registrado' sobre um território.

    Args:
        bairro_ou_comunidade: Ex.: "Maré", "Campo Grande", "Cidade de Deus", "Copacabana".
    """
    from src.isp_loader import CRIMES
    e = pipeline.carregar()
    r = e.resumo
    alvo = sorted(indice().entender(bairro_ou_comunidade).get("bairro", set())) or [
        b for b in r["bairro"] if bairro_ou_comunidade.lower() in b.lower()]
    if not alvo:
        return "Território não reconhecido."
    out = []
    for _, x in r[r["bairro"].isin(alvo[:2])].iterrows():
        ant = sum(x[f"{c}_ant"] for c in CRIMES.values())
        out.append({
            "bairro": x["bairro"], "comunidades": x["comunidades"], "zona": x["zona"],
            "registros_por_crime": {c: int(x[c]) for c in sorted(CRIMES, key=lambda c: -x[c])},
            "crime_mais_registrado": x["crime_mais_volumoso"],
            "acima_da_media_cidade": {c: round(float(x[f"QL_{c}"]), 2) for c in CRIMES
                                      if x[f"QL_{c}"] == x[f"QL_{c}"] and x[f"QL_{c}"] >= 1.15},
            "adolescentes_apreendidos": int(x["aaapai"] + x["cmba"]),
            "presos_flagrante_adultos": int(x["apf"]),
            "pct_prisoes_adolescentes": round(float(x["pct_adolescentes"]) * 100, 1),
            "total_registros": int(x["total_ocorrencias"]),
            "variacao_anual_pct": round(100 * (x["total_ocorrencias"] - ant) / ant, 1) if ant else None,
        })
    return json.dumps(out, ensure_ascii=False, separators=(",", ":"))


FERRAMENTAS = [dados_reais_bairro, ranking_bairros, buscar_contexto, diagnostico_territorio, estatisticas,
               consultar_ficha]


MODELOS_GEMINI = [m.strip() for m in config.GEMINI_MODELOS.split(",") if m.strip()]


def disponivel() -> bool:
    if config.LLM_PROVIDER == "gemini":
        return bool(config.GEMINI_API_KEY)
    try:
        import anthropic
        anthropic.Anthropic()
        return True
    except Exception:
        return False


def perguntar(pergunta: str, historico: list[dict] | None = None) -> str:
    return perguntar_detalhado(pergunta, historico)["texto"]


_cache: dict[str, dict] = {}
_fora_ate: dict[str, float] = {}  # disjuntor: modelo -> horário até quando fica fora da fila


def perguntar_detalhado(pergunta: str, historico: list[dict] | None = None) -> dict:
    """Retorna {"texto", "trace": [{hora, etapa, detalhe, status}], "fontes": [Resultado], "modelo"}.

    Perguntas repetidas (sem histórico) saem do cache: custo zero de tokens."""
    chave = " ".join(pergunta.lower().split())
    if not historico and chave in _cache:
        r = dict(_cache[chave])
        r["trace"] = [{"hora": _agora(), "etapa": "Resposta do cache", "detalhe": "0 tokens gastos", "status": "ok"}]
        return r
    with _lock_agente:
        _fontes.clear()
        exec_ = _executar_gemini if config.LLM_PROVIDER == "gemini" else _executar_claude
        r = exec_(pergunta, historico)
        r["fontes"] = list(_fontes)
        if not historico:
            _cache[chave] = r
        return r


def _agora() -> str:
    return datetime.now().strftime("%H:%M:%S")


def _executar_gemini(pergunta: str, historico: list[dict] | None) -> dict:
    from google import genai
    from google.genai import errors, types

    if not config.GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY não configurada no .env")
    client = genai.Client(api_key=config.GEMINI_API_KEY,
                          http_options=types.HttpOptions(timeout=config.LLM_TIMEOUT_S * 1000,
                                                         retry_options=types.HttpRetryOptions(attempts=1)))
    trace = [{"hora": _agora(), "etapa": "Tarefa recebida", "detalhe": pergunta[:90], "status": "ok"}]
    hist = [types.Content(role="user" if h["role"] == "user" else "model",
                          parts=[types.Part(text=h["content"][:600])])
            for h in (historico or [])[-4:]]
    cfg = types.GenerateContentConfig(
        system_instruction=SISTEMA, tools=FERRAMENTAS, temperature=0.2,
        max_output_tokens=config.LLM_MAX_SAIDA,
        thinking_config=types.ThinkingConfig(thinking_level="low"),
        automatic_function_calling=types.AutomaticFunctionCallingConfig(maximum_remote_calls=5),
    )
    ultimo_erro = None
    agora = time.time()
    fila = [m for m in MODELOS_GEMINI if _fora_ate.get(m, 0) <= agora] or MODELOS_GEMINI[-1:]
    for m in MODELOS_GEMINI:
        if m not in fila:
            trace.append({"hora": _agora(), "etapa": f"{m} pulado", "detalhe": "falhou há pouco (disjuntor 10 min)",
                          "status": "erro"})
    for modelo in fila:
        try:
            chat = client.chats.create(model=modelo, config=cfg, history=hist)
            resp = chat.send_message(pergunta)
        except (errors.ClientError, errors.ServerError) as e:
            code = getattr(e, "code", None)
            if code in (429, 500, 503, 504, 404) or code is None:
                _fora_ate[modelo] = time.time() + 600
                trace.append({"hora": _agora(), "etapa": f"{modelo} indisponível ({code})",
                              "detalhe": "tentando o próximo modelo da cadeia", "status": "erro"})
                ultimo_erro = e
                _fontes.clear()
                continue
            raise
        historico_chat = list(resp.automatic_function_calling_history or [])
        try:
            historico_chat += list(chat.get_history(curated=False))[len(hist):]
        except Exception:
            pass
        vistos = set()
        for h in historico_chat:
            for part in h.parts or []:
                if part.function_call:
                    chave_fc = (part.function_call.name, str(part.function_call.args))
                    if chave_fc in vistos:
                        continue
                    vistos.add(chave_fc)
                    args = ", ".join(f"{k}={v!r}" for k, v in (part.function_call.args or {}).items() if v not in ("", None))
                    trace.append({"hora": _agora(), "etapa": part.function_call.name, "detalhe": args[:110], "status": "ok"})
        texto = (resp.text or "").strip() or "(sem resposta)"
        uso = resp.usage_metadata
        trace.append({"hora": _agora(), "etapa": "Resposta gerada",
                      "detalhe": f"{modelo} · {len(_fontes)} fontes · {getattr(uso, 'total_token_count', 0)} tokens",
                      "status": "ok"})
        return {"texto": texto, "trace": trace, "modelo": modelo,
                "tokens": getattr(uso, "total_token_count", 0) or 0}
    raise RuntimeError(f"Todos os modelos Gemini indisponíveis no momento (cota gratuita ou demanda): {ultimo_erro}")


def _executar_claude(pergunta: str, historico: list[dict] | None) -> dict:
    import anthropic
    from anthropic import beta_tool

    client = anthropic.Anthropic()
    trace = [{"hora": _agora(), "etapa": "Tarefa recebida", "detalhe": pergunta[:90], "status": "ok"}]
    runner = client.beta.messages.tool_runner(
        model=config.CLAUDE_MODEL, max_tokens=16000, system=SISTEMA,
        tools=[beta_tool(f) for f in FERRAMENTAS],
        messages=list(historico or []) + [{"role": "user", "content": pergunta}],
        thinking={"type": "adaptive"}, output_config={"effort": config.CLAUDE_EFFORT},
        betas=["server-side-fallback-2026-07-01"], fallbacks="default", max_iterations=12,
    )
    final = None
    for msg in runner:
        final = msg
        for b in msg.content:
            if b.type == "tool_use":
                args = ", ".join(f"{k}={v!r}" for k, v in (b.input or {}).items() if v not in ("", None))
                trace.append({"hora": _agora(), "etapa": b.name, "detalhe": args[:110], "status": "ok"})
    if final is None or final.stop_reason == "refusal":
        return {"texto": "O modelo recusou ou não respondeu. Reformule com foco em análise e prevenção.",
                "trace": trace, "modelo": config.CLAUDE_MODEL}
    texto = "\n".join(b.text for b in final.content if b.type == "text").strip() or "(sem resposta)"
    trace.append({"hora": _agora(), "etapa": "Resposta gerada",
                  "detalhe": f"{final.model} · {len(_fontes)} fontes", "status": "ok"})
    return {"texto": texto, "trace": trace, "modelo": final.model}
