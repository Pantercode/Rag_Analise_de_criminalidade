"""Envio do PDF via WhatsApp Cloud API (Meta).

Fluxo: upload do PDF -> recebe media_id -> envia mensagem tipo "document".
Requer no .env: WHATSAPP_TOKEN e WHATSAPP_PHONE_NUMBER_ID (Meta for Developers >
WhatsApp > API Setup). Fora da janela de 24h de conversa a Meta exige um
template aprovado para iniciar o contato; por isso `enviar_pdf` primeiro tenta
o template "hello_world" (padrão de contas novas) quando `iniciar=True`.
"""
from __future__ import annotations

import re
from pathlib import Path
from urllib.parse import quote

import requests

import config

BASE = "https://graph.facebook.com"


def configurado() -> bool:
    return bool(config.WA_TOKEN and config.WA_PHONE_ID)


def normalizar_numero(numero: str) -> str:
    n = re.sub(r"\D", "", numero)
    if len(n) in (10, 11):  # DDD + número, sem país
        n = "55" + n
    if not 12 <= len(n) <= 13:
        raise ValueError("Número inválido. Use DDD + número, ex.: 21 99999-9999")
    return n


def _url(path: str) -> str:
    return f"{BASE}/{config.WA_API_VERSION}/{config.WA_PHONE_ID}/{path}"


def _headers() -> dict:
    return {"Authorization": f"Bearer {config.WA_TOKEN}"}


def _upload(pdf: Path) -> str:
    with pdf.open("rb") as fh:
        r = requests.post(_url("media"), headers=_headers(), timeout=60,
                          data={"messaging_product": "whatsapp", "type": "application/pdf"},
                          files={"file": (pdf.name, fh, "application/pdf")})
    r.raise_for_status()
    return r.json()["id"]


def enviar_texto(numero: str, texto: str) -> dict:
    r = requests.post(_url("messages"), headers=_headers(), timeout=30, json={
        "messaging_product": "whatsapp", "to": normalizar_numero(numero), "type": "text",
        "text": {"body": texto[:4000]}})
    r.raise_for_status()
    return r.json()


def enviar_pdf(numero: str, pdf: Path, legenda: str = "", iniciar: bool = False) -> dict:
    if not configurado():
        raise RuntimeError("WhatsApp não configurado: defina WHATSAPP_TOKEN e WHATSAPP_PHONE_NUMBER_ID no .env")
    to = normalizar_numero(numero)
    if iniciar:
        requests.post(_url("messages"), headers=_headers(), timeout=30, json={
            "messaging_product": "whatsapp", "to": to, "type": "template",
            "template": {"name": "hello_world", "language": {"code": "en_US"}}})
    media_id = _upload(pdf)
    r = requests.post(_url("messages"), headers=_headers(), timeout=30, json={
        "messaging_product": "whatsapp", "to": to, "type": "document",
        "document": {"id": media_id, "filename": pdf.name, "caption": legenda[:1000]}})
    r.raise_for_status()
    return r.json()


def link_wa_me(numero: str, texto: str) -> str:
    """Link de conversa (WhatsApp Web/app) com a mensagem preenchida — não exige API."""
    return f"https://wa.me/{normalizar_numero(numero)}?text={quote(texto)}"


# DDDs válidos no Brasil (Anatel)
DDDS_BR = {11, 12, 13, 14, 15, 16, 17, 18, 19, 21, 22, 24, 27, 28, 31, 32, 33, 34, 35, 37, 38, 41, 42, 43, 44,
           45, 46, 47, 48, 49, 51, 53, 54, 55, 61, 62, 63, 64, 65, 66, 67, 68, 69, 71, 73, 74, 75, 77, 79, 81,
           82, 83, 84, 85, 86, 87, 88, 89, 91, 92, 93, 94, 95, 96, 97, 98, 99}

PAISES = [("55", "🇧🇷 Brasil +55"), ("1", "🇺🇸 EUA/Canadá +1"), ("351", "🇵🇹 Portugal +351"),
          ("54", "🇦🇷 Argentina +54"), ("34", "🇪🇸 Espanha +34"), ("44", "🇬🇧 Reino Unido +44")]


def montar_numero(pais: str | None, ddd: str | None, numero: str | None) -> tuple[str, str]:
    """Valida e devolve (E.164 sem '+', exibição formatada). Levanta ValueError com a mensagem do erro."""
    pais = re.sub(r"\D", "", pais or "55")
    ddd = re.sub(r"\D", "", ddd or "")
    num = re.sub(r"\D", "", numero or "")
    if pais == "55":
        if len(ddd) != 2 or int(ddd) not in DDDS_BR:
            raise ValueError("DDD inválido (2 dígitos, ex.: 21).")
        if len(num) != 9 or not num.startswith("9"):
            raise ValueError("Celular deve ter 9 dígitos começando com 9 (ex.: 9 9999-8888).")
        return f"55{ddd}{num}", f"+55 ({ddd}) {num[:5]}-{num[5:]}"
    if not ddd or not 6 <= len(num) <= 11:
        raise ValueError("Informe código de área e número.")
    return f"{pais}{ddd}{num}", f"+{pais} ({ddd}) {num}"
