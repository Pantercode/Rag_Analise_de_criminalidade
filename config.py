"""Configuração central. Valores sensíveis vêm de variáveis de ambiente (.env)."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROC_DIR = DATA_DIR / "processed"
OUT_DIR = ROOT / "outputs"
for _d in (RAW_DIR, PROC_DIR, OUT_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def _load_dotenv() -> None:
    env = ROOT / ".env"
    if not env.exists():
        return
    for line in env.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            v = v.split(" #", 1)[0].split("	#", 1)[0]  # comentário no fim da linha
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv()

# --- Fonte de dados reais: Instituto de Segurança Pública do RJ (dados abertos) ---
ISP_URL = "https://www.ispdados.rj.gov.br/Arquivos/BaseDPEvolucaoMensalCisp.csv"
ISP_REFRESH_HOURS = float(os.getenv("ISP_REFRESH_HOURS", "24"))
# gráficos do PDF: "auto" (Plotly/Chrome, cai para o leve), "plotly" ou "leve" (matplotlib, p/ servidor de 512 MB)
PDF_MOTOR = os.getenv("PDF_MOTOR", "auto").lower()
JANELA_MESES = int(os.getenv("JANELA_MESES", "12"))  # últimos N meses analisados

# --- Base individual (sintética, calibrada pelos números reais do ISP) ---
N_FICHAS = int(os.getenv("N_FICHAS", "8000"))
SEED = int(os.getenv("SEED", "42"))

# --- LLM do agente ---
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini").lower()  # "gemini" (gratuito) ou "claude"
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
# cadeia de fallback: Flash-Lite primeiro (rápido, maior cota gratuita, acerta com as ferramentas);
# os Flash maiores ficam de reserva (na camada gratuita vivem sobrecarregados: 503/504)
LLM_MAX_SAIDA = int(os.getenv("LLM_MAX_SAIDA", "900"))  # teto de tokens por resposta
LLM_TIMEOUT_S = int(os.getenv("LLM_TIMEOUT_S", "25"))  # espera máxima por modelo antes de cair para o próximo
GEMINI_MODELOS = os.getenv("GEMINI_MODELOS", "gemini-3.5-flash-lite,gemini-3.8-flash,gemini-3.5-flash")

# --- Claude (opcional) ---
CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-opus-5-5")
CLAUDE_EFFORT = os.getenv("CLAUDE_EFFORT", "medium")

# --- E-mail (SMTP) ---
# Brevo (API HTTPS, grátis até 300/dia) — funciona onde SMTP é bloqueado (ex.: Render gratuito)
BREVO_API_KEY = os.getenv("BREVO_API_KEY", "")
EMAIL_REMETENTE = os.getenv("EMAIL_REMETENTE", "")  # e-mail verificado como remetente no Brevo
SMTP_HOST = os.getenv("SMTP_HOST", "")
SMTP_PORT = int(os.getenv("SMTP_PORT", "587"))
SMTP_USER = os.getenv("SMTP_USER", "")
SMTP_PASSWORD = os.getenv("SMTP_PASSWORD", "")
SMTP_TLS = os.getenv("SMTP_TLS", "1") == "1"
SMTP_REMETENTE = os.getenv("SMTP_REMETENTE", "RAIZ · Relatórios")

# --- WhatsApp Cloud API (Meta) ---
WA_TOKEN = os.getenv("WHATSAPP_TOKEN", "")
WA_PHONE_ID = os.getenv("WHATSAPP_PHONE_NUMBER_ID", "")
WA_API_VERSION = os.getenv("WHATSAPP_API_VERSION", "v21.0")
WA_VERIFY_TOKEN = os.getenv("WHATSAPP_VERIFY_TOKEN", "troque-este-token")

# --- Premissas do simulador de impacto (ajustáveis no .env) ---
CUSTO_PRESO_MES = float(os.getenv("CUSTO_PRESO_MES", "3000"))  # R$/mês por pessoa custodiada
MESES_PENA_MEDIA = float(os.getenv("MESES_PENA_MEDIA", "30"))
