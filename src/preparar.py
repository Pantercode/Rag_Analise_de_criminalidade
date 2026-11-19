"""Prepara tudo antes do app subir (usado no build do Docker / Render):
baixa a base do ISP-RJ, gera e classifica as fichas e monta o índice do RAG em disco.

    python -m src.preparar
"""
import time

from src import agent, pipeline

if __name__ == "__main__":
    t = time.time()
    e = pipeline.carregar(forcar_download=True)
    print(f"base ISP {e.periodo}: {len(e.resumo)} delegacias, {len(e.fichas)} fichas ({time.time() - t:.0f}s)")
    t = time.time()
    agent.indice()
    print(f"índice do RAG pronto ({time.time() - t:.0f}s)")
