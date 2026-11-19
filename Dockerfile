# RAIZ · imagem para Render (plano gratuito: 512 MB / 0,1 CPU) ou qualquer host Docker
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 MPLBACKEND=Agg \
    PDF_MOTOR=leve ISP_REFRESH_HOURS=168 PORT=10000

WORKDIR /app
COPY requirements-deploy.txt .
RUN pip install --no-cache-dir -r requirements-deploy.txt

COPY . .
# Baixa a base do ISP, gera as fichas e monta o índice do RAG JÁ NA IMAGEM:
# o servidor sobe pronto, sem processamento pesado na inicialização.
RUN python -m src.preparar \
 && python -c "import matplotlib.pyplot as plt; plt.figure(); plt.close('all')" \
 && python -m compileall -q /app

EXPOSE 10000
# 1 processo (o estado fica em memória) com 2 threads (menos pico de memória); timeout alto para o PDF e o agente.
CMD ["sh", "-c", "exec gunicorn app:server --bind 0.0.0.0:${PORT} --workers 1 --threads 2 --timeout 180 --graceful-timeout 30"]
