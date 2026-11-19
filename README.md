# RAIZ — inteligência territorial contra as causas do crime

O RAIZ é um painel para quem decide políticas públicas no Rio de Janeiro. Ele usa os dados oficiais de
criminalidade para responder a uma pergunta que a resposta policial sozinha não responde: **onde e com
quem a prevenção social evita mais crimes por real investido?**

## Por que este projeto existe

A maior parte das pessoas presas no Rio é jovem, está no começo da trajetória (0 ou 1 passagem pela
polícia), está fora da escola e vive com pouca renda. A maioria dos crimes é patrimonial — roubo e furto —,
ligada a motivação econômica. Mesmo assim, a resposta do Estado costuma chegar só depois do crime, na forma
de prisão, que custa caro e tem alta reincidência.

Os dados para agir antes existem: o Instituto de Segurança Pública do RJ (ISP-RJ) publica, mês a mês e por
delegacia, o que acontece em cada território. Mas esses números raramente chegam de forma utilizável a quem
cuida de educação, assistência social, trabalho, saúde e urbanismo — as áreas que podem mexer nas causas.

O RAIZ faz essa ponte. Ele transforma a base do ISP em diagnósticos por bairro e comunidade e recomenda
ações concretas, com custo, público e forma de medir resultado.

## O que ele responde

- **Qual crime predomina em cada bairro e comunidade**, e quais estão acima da média da cidade.
- **Quem está entrando no crime em cada lugar:** idade, escolaridade, trabalho, renda.
- **Qual programa social atende cada perfil:** renda protetiva para famílias de adolescentes, escola em
  tempo integral, primeiro emprego, saída do tráfico, grupos para autores de violência doméstica, entre outros.
- **Com um orçamento X, o que financiar primeiro**, quantas reincidências isso evita e quanto custo prisional
  deixa de existir.
- **Uma recomendação final** para o recorte escolhido: onde agir, para quem, o que fazer, quanto custa, como
  medir e um plano de 90 dias.

Tudo pode ser perguntado em português a um agente de IA e enviado como **relatório em PDF personalizado** por
e-mail para o gestor responsável.

## Para quem é

Secretarias municipais e estaduais (Educação, Assistência Social, Trabalho e Renda, Saúde, Urbanismo,
Segurança Pública), organizações da sociedade civil que atuam nos territórios e pesquisadores de políticas
públicas.

## Princípios e limites

- **Prevenção, não punição.** O objetivo é financiar o que tira pessoas da rota do crime antes da prisão.
- **Dados reais por território, nenhuma pessoa real.** Os números por bairro são do ISP-RJ. As fichas
  individuais são fictícias, geradas para respeitar a LGPD, mas calibradas pelos números reais de cada delegacia
  (volume de prisões, proporção de adolescentes, mix de crimes). Antes de executar qualquer ação, o público deve
  ser confirmado com a base real do órgão.
- **Território não é culpado.** O painel fala da dinâmica criminal de um lugar, nunca dos seus moradores.
- **Premissas à vista.** Efeito dos programas e custo da prisão são premissas ajustáveis no simulador; a
  recomendação sempre propõe um piloto com grupo de comparação para medir o efeito de verdade.
- **Qualidade medida, não prometida.** A IA é testada com perguntas de resposta conhecida e as notas aparecem
  no painel.

## Qualidade da IA (medida)

| | Nota | Como foi medido |
| --- | --- | --- |
| Busca de informações (RAG) | 81/100 | 323 perguntas com gabarito, incluindo erros de digitação e sinônimos |
| Respostas do agente | 10 de 10 | 10 perguntas com resposta conhecida (amostra pequena) |

Para medir de novo: `python -m src.avaliacao` (busca) e `python -m src.avaliacao --agente` (agente; usa a cota
do Gemini).

## Como usar no seu computador

```bash
pip install -r requirements.txt
cp .env.example .env        # coloque sua GEMINI_API_KEY (gratuita em aistudio.google.com)
python app.py               # abre em http://127.0.0.1:8050
```

Na primeira visita, um guia de três passos explica o painel. Filtre por zona, bairro, idade ou crime — ou
clique direto num gráfico — e a página inteira se recalcula.

## Como publicar de graça no Render

1. Suba este repositório para o GitHub.
2. No Render: **New → Blueprint** → escolha o repositório. O arquivo `render.yaml` cria o serviço no plano
   gratuito usando o `Dockerfile`, que já baixa a base do ISP e monta o índice da IA durante o build.
3. Em **Environment**, preencha `GEMINI_API_KEY` e, se quiser envio automático de e-mail, `SMTP_USER` e
   `SMTP_PASSWORD`.
4. **Para não aparecer a tela de "carregando":** o plano gratuito dorme após 15 minutos sem acesso. Cadastre a
   URL `https://SEU-APP.onrender.com/healthz` no [UptimeRobot](https://uptimerobot.com) (grátis) com intervalo
   de 5 minutos. Como reforço, o workflow `.github/workflows/manter-acordado.yml` faz o mesmo: basta criar a
   variável `APP_URL` em *Settings → Secrets and variables → Actions → Variables*. Um serviço ligado o mês todo
   usa ~744 das 750 horas gratuitas mensais.

O plano gratuito tem 512 MB e 0,1 CPU: o app foi ajustado para caber (índice da IA enxuto e PDF gerado sem
navegador), mas as telas respondem mais devagar que no computador. O plano Starter (~US$ 7/mês) dá 5× mais CPU
e nunca dorme.

## Como funciona por dentro

| Etapa | Arquivo |
| --- | --- |
| Baixa e resume a base do ISP-RJ por delegacia | `src/isp_loader.py` |
| Gera as fichas fictícias calibradas e classifica perfil, risco e programa | `src/synthetic.py`, `src/classifier.py` |
| Diagnóstico de melhorias por território | `src/diagnostico.py` |
| Gráficos com a conclusão no título e simulador | `src/insights.py`, `src/charts.py`, `src/conclusions.py` |
| Recomendação final do recorte | `src/recomendacao.py` |
| Busca híbrida (RAG) e agente com ferramentas (Gemini) | `src/rag.py`, `src/agent.py` |
| Avaliação de qualidade | `src/avaliacao.py` |
| PDF personalizado e envio por e-mail | `src/report_pdf.py`, `src/pdf_graficos.py`, `src/email_envio.py` |
| Painel | `app.py`, `assets/` |
