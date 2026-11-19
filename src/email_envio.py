"""Envio do relatório por e-mail (SMTP) — gratuito com Gmail, Outlook ou o servidor do órgão.

Configuração no .env:
    SMTP_HOST=smtp.gmail.com
    SMTP_PORT=587                # 587 = STARTTLS · 465 = SSL
    SMTP_USER=seu.email@gmail.com
    SMTP_PASSWORD=senha-de-app   # Gmail: myaccount.google.com/apppasswords (exige verificação em 2 etapas)
    SMTP_REMETENTE=RAIZ · Relatórios

Sem SMTP configurado, o painel usa um link mailto: (abre o programa de e-mail com assunto e
texto prontos; o PDF é baixado para anexar).
"""
from __future__ import annotations

import re
import smtplib
import ssl
from email.message import EmailMessage
from email.utils import formataddr, make_msgid
from html import escape
from pathlib import Path
from urllib.parse import quote

import config

_RE_EMAIL = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")


def configurado() -> bool:
    return bool((config.BREVO_API_KEY and config.EMAIL_REMETENTE) or
                (config.SMTP_HOST and config.SMTP_USER and config.SMTP_PASSWORD))


def _enviar_brevo(destinos, assunto, texto, html, pdf: Path) -> None:
    """Brevo transactional e-mail API (HTTPS). Não depende das portas SMTP."""
    import base64

    import requests
    r = requests.post("https://api.brevo.com/v3/smtp/email", timeout=60, headers={
        "api-key": config.BREVO_API_KEY, "accept": "application/json", "content-type": "application/json"}, json={
        "sender": {"name": config.SMTP_REMETENTE, "email": config.EMAIL_REMETENTE},
        "to": [{"email": d} for d in destinos],
        "subject": assunto, "textContent": texto, "htmlContent": html,
        "attachment": [{"name": pdf.name, "content": base64.b64encode(pdf.read_bytes()).decode()}],
    })
    if r.status_code >= 300:
        raise RuntimeError(f"Brevo {r.status_code}: {r.text[:200]}")


def validar(destinos: str | None) -> list[str]:
    """'a@x.com, b@y.org' -> ['a@x.com', 'b@y.org']. Levanta ValueError com a mensagem do erro."""
    lista = [d.strip() for d in re.split(r"[,;\s]+", destinos or "") if d.strip()]
    if not lista:
        raise ValueError("Informe ao menos um e-mail.")
    ruins = [d for d in lista if not _RE_EMAIL.match(d)]
    if ruins:
        raise ValueError(f"E-mail inválido: {', '.join(ruins)}")
    if len(lista) > 20:
        raise ValueError("Máximo de 20 destinatários por envio.")
    return lista


def montar(nome: str | None, orgao: str | None, filtros: str, msg: str | None,
           destaques: list[str], arquivo: str) -> tuple[str, str, str]:
    """Devolve (assunto, texto_simples, html)."""
    primeiro = (nome or "").split()[0] if nome else ""
    assunto = f"Relatório RAIZ de tratativa · {filtros}" + (f" · para {primeiro}" if primeiro else "")
    saud = f"Olá, {primeiro}!" if primeiro else "Olá!"
    abertura = (f"Segue em anexo o relatório RAIZ de tratativa" + (f" preparado para {orgao}" if orgao else "")
                + f", com recorte em {filtros}.")
    resumo = ("O documento traz os crimes que predominam em cada território (dados oficiais do ISP-RJ), o perfil "
              "dos casos, o diagnóstico de melhorias por território e os programas sociais recomendados, "
              "com a estimativa de impacto.")
    texto = "\n\n".join([saud, abertura, resumo] + ([msg] if msg else [])
                        + ["Destaques:\n" + "\n".join(f"• {d}" for d in destaques)]
                        + [f"Anexo: {arquivo}", "—\nRAIZ · Inteligência territorial contra o crime"])
    li = "".join(f'<li style="margin:0 0 8px">{escape(d)}</li>' for d in destaques)
    pessoal = (f'<p style="margin:0 0 14px;padding:10px 14px;border-left:3px solid #1fa896;background:#f3faf8;'
               f'font-style:italic">{escape(msg)}</p>') if msg else ""
    html = f"""<!doctype html><html><body style="margin:0;background:#f4f4f1;font-family:Segoe UI,Arial,sans-serif;color:#0b0b0b">
<div style="max-width:620px;margin:0 auto;background:#ffffff;border:1px solid #e1e0d9">
  <div style="background:#0b0d0d;padding:22px 26px;border-bottom:3px solid #2ee6c5">
    <div style="color:#2ee6c5;font:600 22px Segoe UI,Arial">raiz</div>
    <div style="color:#9fb3af;font:11px Consolas,monospace;letter-spacing:2px">INTELIGÊNCIA TERRITORIAL CONTRA O CRIME</div>
  </div>
  <div style="padding:26px">
    <p style="margin:0 0 12px;font-size:16px">{escape(saud)}</p>
    <p style="margin:0 0 12px;line-height:1.55">{escape(abertura)}</p>
    <p style="margin:0 0 16px;line-height:1.55;color:#52514e">{escape(resumo)}</p>
    {pessoal}
    <div style="font:600 11px Consolas,monospace;letter-spacing:1.5px;color:#1c5cab;margin:4px 0 8px">DESTAQUES</div>
    <ul style="margin:0 0 18px;padding-left:18px;line-height:1.5">{li}</ul>
    <div style="border:1px solid #e1e0d9;padding:12px 14px;display:block">
      <b style="color:#e34948">PDF</b>&nbsp;&nbsp;{escape(arquivo)} <span style="color:#898781">· em anexo</span>
    </div>
  </div>
  <div style="padding:14px 26px;background:#f9f9f7;color:#898781;font-size:11px;line-height:1.5">
    Números por bairro: ISP-RJ (dados abertos). Fichas individuais: fictícias e calibradas (LGPD).
    Efeitos de programas: premissas ilustrativas.
  </div>
</div></body></html>"""
    return assunto, texto, html


def enviar(destinos: list[str], assunto: str, texto: str, html: str, pdf: Path) -> None:
    if not configurado():
        raise RuntimeError("E-mail não configurado: defina BREVO_API_KEY + EMAIL_REMETENTE (ou SMTP_*) no .env")
    if config.BREVO_API_KEY and config.EMAIL_REMETENTE:
        return _enviar_brevo(destinos, assunto, texto, html, pdf)
    m = EmailMessage()
    m["Subject"] = assunto
    m["From"] = formataddr((config.SMTP_REMETENTE, config.SMTP_USER))
    m["To"] = ", ".join(destinos)
    m["Message-ID"] = make_msgid(domain=config.SMTP_USER.split("@")[-1])
    m.set_content(texto)
    m.add_alternative(html, subtype="html")
    m.add_attachment(pdf.read_bytes(), maintype="application", subtype="pdf", filename=pdf.name)
    ctx = ssl.create_default_context()
    if config.SMTP_PORT == 465:
        with smtplib.SMTP_SSL(config.SMTP_HOST, config.SMTP_PORT, context=ctx, timeout=15) as s:
            s.login(config.SMTP_USER, config.SMTP_PASSWORD)
            s.send_message(m)
    else:
        with smtplib.SMTP(config.SMTP_HOST, config.SMTP_PORT, timeout=15) as s:
            if config.SMTP_TLS:
                s.starttls(context=ctx)
            if config.SMTP_PASSWORD:
                s.login(config.SMTP_USER, config.SMTP_PASSWORD)
            s.send_message(m)


def link_mailto(destinos: list[str], assunto: str, texto: str) -> str:
    corpo = texto if len(texto) < 1500 else texto[:1500] + "…"
    return f"mailto:{','.join(destinos)}?subject={quote(assunto)}&body={quote(corpo)}"
