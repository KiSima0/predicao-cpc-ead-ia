# Predição do Conceito Preliminar de Curso (CPC) de Graduação EAD no Brasil

Projeto final da disciplina de Inteligência Artificial (UESPI — Ciência da Computação). O objetivo é desenvolver e comparar modelos de aprendizado de máquina para estimar o `cpc_continuo` (0 a 5) de cursos de graduação na modalidade EAD a partir de características acadêmicas, administrativas e geográficas.

## Base de Dados
- **Fonte:** *Brazil Online Degree Ratings (MEC/Enade): Enade, CPC e IGC* (Kaggle / dados oficiais do INEP e Censo da Educação Superior 2024).
- **Arquivos:** `dados/raw/cursos_ead_avaliados.csv` e `dados/raw/instituicoes_ead.csv`.

## Estrutura do Projeto
- `dados/raw/`: Dados brutos originais.
- `dados/processed/`: Base tratada e filtrada (3.239 cursos com `cpc_continuo` válido e sem variáveis de vazamento).
- `src/01_preparacao_eda.py`: Limpeza, cruzamento de tabelas, análise exploratória (EDA) e exportação dos dados limpos.
- `src/02_modelos.py`: Treinamento e validação cruzada (Dummy Regressor, Regressão Linear, Árvore de Decisão e Random Forest).
- `src/03_avaliacao.py`: Avaliação no conjunto de teste (80/20 agrupado por instituição), métricas (MAE, RMSE, R²) e gráficos de resíduos.
- `graficos/`: Visualizações geradas pelos scripts.

## Como Instalar e Reproduzir
1. Instale as dependências:
   ```bash
   pip install -r requirements.txt
   ```
2. Execute os scripts na ordem:
   ```bash
   python src/01_preparacao_eda.py
   python src/02_modelos.py
   python src/03_avaliacao.py
   ```
*Nota: Todas as divisões e modelos utilizam semente aleatória fixa (`random_state=42`) para reprodutibilidade.*