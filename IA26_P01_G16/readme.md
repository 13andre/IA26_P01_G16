# IA26_P01_G16 — Comida local: agente de rotas de recolha e entrega

**Grupo 16** · Inteligência Artificial 2026-27

Repositório (GitHub, privado): https://github.com/13andre/IA26_P01_G16

## Ficheiros
- `Proj01.ipynb` — notebook principal (introdução, resumo da EDA, problema e abordagem, implementação, resultados e conclusão)
- `EDA.ipynb` — análise exploratória de dados
- `model.py` — modelo do problema (pedidos, veículos, custo, verificador de viabilidade)
- `algorithms.py` — heurísticas, Greedy, A*, Hill-Climbing e CSP
- `test_model.py`, `test_algorithms.py` — testes automáticos
- `data_tiny/` — dataset pequeno (CSV)

## Como correr
Instalar `pandas`, `numpy`, `matplotlib` e `jupyter`. Abrir a pasta, executar todas as células de `EDA.ipynb` e `Proj01.ipynb` (cerca de 40 s o segundo).
Testes: `python -m unittest test_model test_algorithms -v`
