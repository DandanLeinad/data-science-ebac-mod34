# Módulo 34 - Regressão: Conceitos Avançados

Projeto prático de regressão polinomial com regularização (Ridge, Lasso, ElasticNet) para previsão de aluguel residencial.

## Dataset
- **ALUGUEL_MOD12.csv** — 7.203 imóveis, 7 variáveis (Valor_Aluguel, Valor_Condominio, Metragem, N_Quartos, N_banheiros, N_Suites, N_Vagas)
- Variável alvo: `Valor_Aluguel`
- Variável preditora escolhida: `Metragem` (diferente da aula que usou Valor_Condominio)

## Pipeline
| Etapa | Modelo | R² Teste |
|-------|--------|----------|
| Linear (baseline) | LinearRegression | 0.535 |
| Polinomial grau 2 | LinearRegression + PolynomialFeatures(2) | 0.542 |
| **Polinomial grau 2 + Regularização** | Ridge/Lasso/ElasticNet (CV) | 0.542 (sem ganho) |
| Polinomial grau 4 (sem reg) | LinearRegression | **0.337** ❌ |
| **Polinomial grau 4 + Regularização** | **Ridge (alpha=100k)** | **0.560** ⭐ |

## Principais Insights
1. **Degree 2 já é forte** (54% com 1 feature). Regularização não melhora — não há multicolinearidade severa.
2. **Degree 4 sem regularização = desastre** (R²=0.34). Multicolinearidade extrema entre x, x², x³, x⁴.
3. **Degree 4 COM regularização (Pipeline + StandardScaler) = MELHOR modelo** (R²=0.560). Ridge venceu por margem mínima.
4. **Pipeline(StandardScaler + Modelo) é obrigatório** para regularização com features polinomiais — elimina warnings de convergência e matriz mal condicionada.

## Como rodar
```bash
# Ativar venv
.venv\Scripts\activate

# Instalar dependências
uv sync

# Abrir notebook
jupyter notebook "Profissao Cientista de Dados M34 Pratique.ipynb"
```

## Dependências
- Python ≥ 3.13
- pandas, numpy, scikit-learn, matplotlib, seaborn
- Gerenciado com `uv` (pyproject.toml + uv.lock)