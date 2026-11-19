# RAIZ · Inteligência territorial contra o crime (Rio de Janeiro)

Painel em tempo real que cruza os **dados oficiais do ISP-RJ** com perfis de pessoas presas para
responder: *qual crime predomina em cada bairro e comunidade, quem está entrando no crime (idade,
escola, renda) e qual programa social ataca a causa*. Tudo vira um **PDF personalizado** que pode
ser enviado pelo **WhatsApp**.

## Como rodar

```bash
pip install -r requirements.txt
cp .env.example .env        # coloque sua GEMINI_API_KEY
python app.py               # abre em http://127.0.0.1:8050
```

`DEV=1 python app.py` reinicia o servidor sozinho quando o código muda (aperte F5 para ver).

## O que tem no painel

| Bloco | O que responde |
|---|---|
| Card principal + nuvem 3D | Quem são os casos do recorte; cor = risco de reincidência |
| Crimes predominantes por bairro | Os 3 crimes que mais ocorrem em cada bairro/comunidade + quais estão acima da média da cidade (ISP real). "Detalhes" filtra; "← Voltar" desfaz |
| Diagnóstico de melhorias | Para cada território: ações de educação, trabalho, urbanismo, saúde, proteção e segurança, com prioridade, justificativa e indicador |
| Análises 01–07 | Cada título é a conclusão do gráfico, recalculada a cada filtro |
| Simulador | Com o orçamento X, o que financiar primeiro, quantas reincidências evita e o saldo fiscal |
| Agente (lateral) | Perguntas em linguagem natural; mostra a trilha de ferramentas e as fontes usadas |
| Qualidade da IA | Assertividade do RAG e acurácia do agente (0–100) |
| ✆ Enviar relatório | Janela com nome, órgão, WhatsApp (país + DDD + 9XXXX-XXXX) e prévia da mensagem |

## Dados

- **Reais:** ISP-RJ `BaseDPEvolucaoMensalCisp.csv` (mensal por delegacia, 2003→hoje), baixado
  automaticamente. O RJ foi escolhido por ter a base aberta mais granular do país.
- **Fictícios:** as fichas individuais (nome, idade, local da prisão, passagens) são geradas para
  respeitar a LGPD, mas calibradas por delegacia pelo volume real de prisões, pela proporção real de
  adolescentes apreendidos e pelo mix real de crimes. Para usar dados reais de um órgão conveniado,
  troque `gerar_fichas` em `src/synthetic.py` mantendo as mesmas colunas.
- **Premissas:** efeitos dos programas e custos de custódia são ilustrativos e ajustáveis.

## IA

- **RAG híbrido** (`src/rag.py`): palavras + n-gramas de caracteres + semântico (LSA), fusão RRF
  **por tipo de documento**, detector de intenção, reconhecimento de bairros/comunidades tolerante a
  erro de digitação, MMR. Roda local, sem custo.
- **Agente** (`src/agent.py`): Gemini com chamada automática de ferramentas (`dados_reais_bairro`,
  `ranking_bairros`, `buscar_contexto`, `diagnostico_territorio`, `estatisticas`, `consultar_ficha`).
  Cadeia de modelos `3.5-flash-lite → 3.8-flash → 3.5-flash` com disjuntor (modelo sobrecarregado fica
  10 min fora). Economia de tokens: raciocínio "low", teto de 900 tokens, trechos curtos, histórico
  curto e cache de respostas repetidas.

### Avaliação

```bash
python -m src.avaliacao            # RAG: 323 perguntas com gabarito (grátis, ~1 min)
python -m src.avaliacao --agente   # + agente: 10 perguntas com gabarito (usa a cota do Gemini)
```

## Envio do relatório (botão "✉ Enviar relatório")

A janela pergunta nome, órgão (opcional) e o canal. O PDF sai personalizado (capa "Preparado para…",
carta de abertura e ações do eixo do órgão em destaque).

### E-mail (padrão)

- **Automático e gratuito via SMTP:** preencha `SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, `SMTP_PASSWORD` no `.env`.
  Gmail: `smtp.gmail.com`, porta `587`, e uma **senha de app** (myaccount.google.com/apppasswords, exige
  verificação em 2 etapas). Outlook: `smtp.office365.com`, `587`. Aceita vários destinatários separados por vírgula.
  O e-mail vai com texto + versão HTML com os destaques do recorte + PDF anexado.
- **Sem SMTP:** o PDF é baixado e seu programa de e-mail abre com destinatário, assunto e texto prontos — só anexar.

## WhatsApp

- **Sem configurar nada:** o botão gera o PDF personalizado, baixa e abre a conversa no WhatsApp com
  a mensagem pronta; basta anexar o PDF.
- **Automático:** preencha `WHATSAPP_TOKEN` e `WHATSAPP_PHONE_NUMBER_ID` (WhatsApp Cloud API da Meta).
  O webhook `/webhook` também responde mensagens: `relatorio Maré` → recebe o PDF da Maré.

## Estrutura

```
app.py                 painel (Dash) + webhook WhatsApp
config.py              configuração (.env)
src/isp_loader.py      download e resumo dos dados ISP-RJ
src/synthetic.py       fichas fictícias calibradas
src/classifier.py      perfil, risco, segmentos, programas, simulação
src/diagnostico.py     diagnóstico de melhorias por território
src/insights.py        gráficos com manchete-conclusão + simulador narrativo
src/charts.py          cubos 3D e demais gráficos
src/conclusions.py     achados e conclusões automáticas
src/rag.py             RAG híbrido
src/agent.py           agente (Gemini / Claude)
src/avaliacao.py       avaliação RAG + agente
src/report_pdf.py      PDF personalizado
src/whatsapp.py        envio (Cloud API ou WhatsApp Web)
```
