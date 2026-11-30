# Predição do CPC de Cursos de Graduação a Distância

## Sobre o Projeto

Este projeto tem como objetivo desenvolver modelos de Inteligência Artificial capazes de prever o **CPC contínuo (Conceito Preliminar de Curso)** de cursos de graduação na modalidade de Educação a Distância (EAD), utilizando características dos cursos e das instituições de ensino superior.

O problema é tratado como uma tarefa de **regressão**, na qual a variável-alvo é `cpc_continuo`.

São utilizados três algoritmos de aprendizado de máquina:

- Regressão Linear;
- Árvore de Decisão;
- Random Forest.

Além deles, utiliza-se um modelo `DummyRegressor` como baseline, permitindo comparar o desempenho dos algoritmos com uma abordagem simples de referência.

## Fonte dos Dados

O conjunto de dados foi obtido no Kaggle:

- **Dataset:** Brazil Online Degree Ratings (MEC/ENADE/CPC 2026).
- **Autor:** eujoaomartinho.
- **Link:** https://www.kaggle.com/datasets/eujoaomartinho/brazil-online-degree-ratings-mecenade-2026

O dataset reúne informações sobre cursos e instituições de ensino superior, incluindo indicadores relacionados ao ENADE, CPC, IGC e ao Censo da Educação Superior.

São utilizados dois arquivos CSV:

- `cursos_ead_avaliados.csv`: informações dos cursos de graduação avaliados.
- `instituicoes_ead.csv`: informações das instituições de ensino superior.

Para utilizar os dados, coloque os dois arquivos no diretório `dados/raw/`.

Consulte a página original do dataset para verificar a licença e as condições de uso e redistribuição dos dados.

## Estrutura do Projeto

- `dados/raw/`: arquivos CSV originais utilizados no projeto.
- `dados/processed/`: base tratada e conjuntos de treinamento, validação e teste.
- `src/01_preparacao_eda.py`: limpeza, integração das tabelas, análise exploratória e exportação da base preparada.
- `src/02_modelos.py`: divisão dos dados por instituição, pré-processamento e treinamento dos quatro modelos.
- `src/03_avaliacao.py`: comparação dos modelos na validação, seleção pelo menor MAE e avaliação final no teste.
- `modelos/`: pipelines treinados e metadados da modelagem.
- `graficos/`: visualizações geradas durante a análise exploratória.
- `resultados/`: métricas, previsões, análise de erros e gráficos da avaliação.

## Metodologia

A variável-alvo utilizada é `cpc_continuo`. As variáveis preditoras são:

- `area`;
- `grau`;
- `ano_avaliacao`;
- `categoria_administrativa`;
- `uf`;
- `organizacao_academica`.

O pré-processamento inclui o tratamento de valores ausentes e a codificação das variáveis categóricas por meio de `OneHotEncoder`.

Os dados são divididos em conjuntos de treinamento, validação e teste. O treinamento utiliza os três algoritmos de regressão e o modelo baseline para posterior comparação.

## Protocolo Experimental

A divisão dos dados utiliza `GroupShuffleSplit`, considerando `codigo_ies` como variável de agrupamento. Dessa forma, cursos de uma mesma instituição não aparecem em partições diferentes, evitando que informações de instituições presentes no treinamento sejam utilizadas na avaliação.

A divisão é realizada em duas etapas:

1. Primeiro, 20% dos grupos são reservados para teste.
2. Depois, 25% dos grupos restantes são destinados à validação.

Na execução atual, a distribuição resultou em:

| Conjunto | Registros | Instituições |
|---|---:|---:|
| Treinamento | 1.946 | 227 |
| Validação | 561 | 76 |
| Teste | 732 | 76 |

As proporções de registros podem diferir das proporções de grupos, pois as instituições possuem quantidades diferentes de cursos.

O pré-processamento é ajustado somente com os dados de treinamento. A seleção do melhor algoritmo utiliza o conjunto de validação, enquanto o conjunto de teste permanece reservado para a avaliação final.

As sementes utilizadas são:

- Divisão de teste: `random_state=42`.
- Divisão de validação: `random_state=43`.
- Modelos com componente aleatório: `random_state=42`.

## Avaliação dos Modelos

O desempenho dos modelos é avaliado utilizando as seguintes métricas:

- **MAE (Mean Absolute Error):** representa o erro absoluto médio entre os valores reais e previstos.
- **RMSE (Root Mean Squared Error):** representa a raiz do erro quadrático médio, atribuindo maior peso a erros maiores.
- **R² (Coeficiente de Determinação):** indica quanto da variabilidade da variável-alvo é explicada pelo modelo.

O melhor algoritmo preditivo é selecionado com base no menor MAE obtido no conjunto de validação. Após essa seleção, os modelos são avaliados no conjunto de teste, que não é utilizado para ajustar ou escolher os algoritmos.

Também são realizadas análises dos erros e comparações de desempenho entre diferentes grupos de cursos.

## Ambiente de Desenvolvimento

Versões utilizadas no desenvolvimento e na execução do projeto:

- Python: `3.14.6`
- pandas: `3.0.3`
- numpy: `2.5.0`
- scikit-learn: `1.9.0`
- matplotlib: `3.11.0`
- seaborn: `0.13.2`
- joblib: `1.5.3`

As dependências estão especificadas no arquivo `requirements.txt`.

## Como Reproduzir

Certifique-se de que os arquivos CSV originais estejam disponíveis no diretório `dados/raw/`.

Crie um ambiente virtual:

```bash
python -m venv .venv
```

Ative o ambiente virtual.

No Windows (PowerShell):

```powershell
.venv\Scripts\Activate.ps1
```

No Linux ou macOS:

```bash
source .venv/bin/activate
```

Instale as dependências:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Execute os scripts na ordem indicada:

```bash
python src/01_preparacao_eda.py
python src/02_modelos.py
python src/03_avaliacao.py
```

O primeiro script realiza a preparação e a análise exploratória dos dados. O segundo divide os dados, aplica o pré-processamento e treina os modelos. O terceiro compara os resultados, seleciona o melhor algoritmo com base na validação e realiza a avaliação final no conjunto de teste.

Os arquivos processados, modelos treinados, métricas e gráficos são gerados nos respectivos diretórios do projeto.