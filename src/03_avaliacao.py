import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

# ============================================================
# CONFIGURAÇÕES
# ============================================================

DIRETORIO_RAIZ = Path(__file__).resolve().parents[1]

DIRETORIO_PROCESSADOS = DIRETORIO_RAIZ / "dados" / "processed"

DIRETORIO_MODELOS = DIRETORIO_RAIZ / "modelos"

DIRETORIO_RESULTADOS = DIRETORIO_RAIZ / "resultados"

DIRETORIO_GRAFICOS = DIRETORIO_RESULTADOS / "graficos"

VARIAVEIS_PREDITIVAS = [
    "area",
    "grau",
    "ano_avaliacao",
    "categoria_administrativa",
    "uf",
    "organizacao_academica",
]

VARIAVEL_ALVO = "cpc_continuo"

COLUNA_CURSO = "codigo_curso"
COLUNA_INSTITUICAO = "codigo_ies"

MODELOS = [
    "baseline_dummy",
    "regressao_linear",
    "arvore_decisao",
    "random_forest",
]

MODELOS_PREDITIVOS = [
    "regressao_linear",
    "arvore_decisao",
    "random_forest",
]

COLUNAS_ANALISE_GRUPO = [
    "area",
    "grau",
    "uf",
    "categoria_administrativa",
]

MIN_AMOSTRAS_GRUPO = 10


# ============================================================
# CARREGAMENTO E VALIDAÇÃO DOS ARQUIVOS
# ============================================================


def carregar_metadados():
    """Carrega os metadados gerados durante a modelagem."""

    caminho = DIRETORIO_MODELOS / "metadados_modelagem.json"

    if not caminho.exists():
        raise FileNotFoundError(f"Metadados não encontrados: {caminho}")

    with open(caminho, "r", encoding="utf-8") as arquivo:
        metadados = json.load(arquivo)

    variaveis_esperadas = metadados.get("variaveis_preditivas")

    if variaveis_esperadas != VARIAVEIS_PREDITIVAS:
        raise ValueError(
            "As variáveis preditivas dos metadados "
            "não correspondem às configuradas na avaliação."
        )

    if metadados.get("variavel_alvo") != VARIAVEL_ALVO:
        raise ValueError(
            "A variável alvo dos metadados é diferente "
            "da variável configurada na avaliação."
        )

    return metadados


def carregar_particao(nome_arquivo, nome_particao):
    """Carrega uma partição e verifica sua estrutura."""

    caminho = DIRETORIO_PROCESSADOS / nome_arquivo

    if not caminho.exists():
        raise FileNotFoundError(f"Partição não encontrada: {caminho}")

    dados = pd.read_csv(caminho)

    colunas_obrigatorias = [
        COLUNA_CURSO,
        COLUNA_INSTITUICAO,
        *VARIAVEIS_PREDITIVAS,
        VARIAVEL_ALVO,
    ]

    colunas_ausentes = [
        coluna for coluna in colunas_obrigatorias if coluna not in dados.columns
    ]

    if colunas_ausentes:
        raise ValueError(
            f"A partição {nome_particao} não possui as colunas: {colunas_ausentes}"
        )

    if dados.empty:
        raise ValueError(f"A partição {nome_particao} está vazia.")

    if dados[[COLUNA_CURSO, COLUNA_INSTITUICAO]].isna().any().any():
        raise ValueError(
            f"Foram encontrados identificadores ausentes na partição {nome_particao}."
        )

    dados[VARIAVEL_ALVO] = pd.to_numeric(
        dados[VARIAVEL_ALVO],
        errors="coerce",
    )

    if dados[VARIAVEL_ALVO].isna().any():
        raise ValueError(
            f"A variável CPC possui valores inválidos na partição {nome_particao}."
        )

    if not np.isfinite(dados[VARIAVEL_ALVO]).all():
        raise ValueError(
            f"A variável CPC possui valores infinitos na partição {nome_particao}."
        )

    return dados


def verificar_particoes(treinamento, validacao, teste):
    """
    Confirma que cursos e instituições não foram
    distribuídos entre partições diferentes.
    """

    particoes = {
        "treinamento": treinamento,
        "validacao": validacao,
        "teste": teste,
    }

    nomes = list(particoes.keys())

    for indice_a in range(len(nomes)):
        for indice_b in range(indice_a + 1, len(nomes)):
            nome_a = nomes[indice_a]
            nome_b = nomes[indice_b]

            dados_a = particoes[nome_a]
            dados_b = particoes[nome_b]

            instituicoes_comuns = set(dados_a[COLUNA_INSTITUICAO]) & set(
                dados_b[COLUNA_INSTITUICAO]
            )

            cursos_comuns = set(dados_a[COLUNA_CURSO]) & set(dados_b[COLUNA_CURSO])

            if instituicoes_comuns:
                raise ValueError(
                    f"Existem instituições em comum entre {nome_a} e {nome_b}."
                )

            if cursos_comuns:
                raise ValueError(f"Existem cursos em comum entre {nome_a} e {nome_b}.")

    print(
        "Verificação das partições concluída: "
        "não existem instituições ou cursos compartilhados."
    )


def carregar_modelos():
    """Carrega os pipelines treinados na etapa anterior."""

    print("\nCarregando modelos treinados...")

    modelos = {}

    for nome in MODELOS:
        caminho = DIRETORIO_MODELOS / f"{nome}.joblib"

        if not caminho.exists():
            raise FileNotFoundError(f"Modelo não encontrado: {caminho}")

        modelo = joblib.load(caminho)

        if not hasattr(modelo, "predict"):
            raise TypeError(
                f"O arquivo {nome} não contém um modelo com método predict."
            )

        modelos[nome] = modelo

        print(f"Modelo carregado: {nome}")

    return modelos


# ============================================================
# MÉTRICAS E PREVISÕES
# ============================================================


def calcular_metricas(y_real, y_previsto, nome_modelo):
    """
    Calcula as métricas de avaliação dos modelos.

    O resíduo é calculado como:
    valor real - valor previsto.

    Resíduo positivo indica que o modelo subestimou o CPC.
    Resíduo negativo indica que o modelo superestimou o CPC.
    """

    y_real = np.asarray(y_real, dtype=float)
    y_previsto = np.asarray(y_previsto, dtype=float)

    residuos = y_real - y_previsto

    mae = mean_absolute_error(
        y_real,
        y_previsto,
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_real,
            y_previsto,
        )
    )

    if len(y_real) >= 2 and np.unique(y_real).size > 1:
        r2 = r2_score(
            y_real,
            y_previsto,
        )
    else:
        r2 = np.nan

    erro_medio = np.mean(residuos)

    return {
        "modelo": nome_modelo,
        "mae": float(mae),
        "rmse": float(rmse),
        "r2": float(r2),
        "erro_medio": float(erro_medio),
    }


def gerar_previsoes(modelos, dados):
    """Realiza previsões utilizando os pipelines carregados."""

    X = dados[VARIAVEIS_PREDITIVAS]

    previsoes = {}

    for nome, modelo in modelos.items():
        resultado = np.asarray(
            modelo.predict(X),
            dtype=float,
        ).reshape(-1)

        if len(resultado) != len(dados):
            raise ValueError(
                f"O modelo {nome} retornou uma quantidade "
                "de previsões diferente da quantidade de registros."
            )

        if not np.isfinite(resultado).all():
            raise ValueError(
                f"O modelo {nome} produziu previsões "
                "com valores infinitos ou inválidos."
            )

        previsoes[nome] = resultado

    return previsoes


def avaliar_modelos(modelos, dados):
    """Calcula as métricas de todos os modelos em uma partição."""

    previsoes = gerar_previsoes(
        modelos,
        dados,
    )

    resultados = []

    y_real = dados[VARIAVEL_ALVO].values

    for nome, y_previsto in previsoes.items():
        resultado = calcular_metricas(
            y_real,
            y_previsto,
            nome,
        )

        resultados.append(resultado)

    metricas = pd.DataFrame(resultados)

    return metricas, previsoes


# ============================================================
# SELEÇÃO DO MODELO
# ============================================================


def selecionar_modelo(metricas_validacao):
    """
    Seleciona o melhor algoritmo de regressão usando
    exclusivamente os resultados da validação.

    O baseline é utilizado como referência, não como
    candidato à seleção do algoritmo principal.
    """

    resultados_candidatos = metricas_validacao[
        metricas_validacao["modelo"].isin(MODELOS_PREDITIVOS)
    ].copy()

    if resultados_candidatos.empty:
        raise ValueError(
            "Não foram encontrados resultados dos modelos "
            "de regressão para realizar a seleção."
        )

    resultados_candidatos = resultados_candidatos.sort_values(
        by=["mae", "rmse"],
        ascending=[True, True],
    )

    melhor_modelo = resultados_candidatos.iloc[0]["modelo"]

    mae_melhor_modelo = float(resultados_candidatos.iloc[0]["mae"])

    linha_baseline = metricas_validacao[
        metricas_validacao["modelo"] == "baseline_dummy"
    ]

    if not linha_baseline.empty:
        mae_baseline = float(linha_baseline.iloc[0]["mae"])

        print(f"\nMAE do baseline na validação: {mae_baseline:.4f}")

        print(f"MAE do melhor algoritmo na validação: {mae_melhor_modelo:.4f}")

        if mae_melhor_modelo >= mae_baseline:
            print(
                "\nATENÇÃO: nenhum dos algoritmos avaliados "
                "superou o baseline em MAE na validação."
            )
        else:
            melhoria = ((mae_baseline - mae_melhor_modelo) / mae_baseline) * 100

            print(f"Melhoria de MAE em relação ao baseline: {melhoria:.2f}%")

    print(f"\nModelo selecionado pela validação: {melhor_modelo}")

    return melhor_modelo


# ============================================================
# SALVAMENTO DOS RESULTADOS
# ============================================================


def salvar_tabela(dados, nome_arquivo):
    """Salva uma tabela de resultados em CSV."""

    caminho = DIRETORIO_RESULTADOS / nome_arquivo

    dados.to_csv(
        caminho,
        index=False,
        encoding="utf-8-sig",
    )

    print(f"Resultado salvo: {caminho}")


def salvar_previsoes_teste(
    teste,
    previsoes_teste,
    melhor_modelo,
):
    """Salva as previsões dos modelos para cada curso do teste."""

    colunas_identificacao = [
        COLUNA_CURSO,
        COLUNA_INSTITUICAO,
        VARIAVEL_ALVO,
    ]

    resultado = teste[colunas_identificacao].copy().reset_index(drop=True)

    resultado = resultado.rename(
        columns={
            VARIAVEL_ALVO: "cpc_real",
        }
    )

    for nome, valores in previsoes_teste.items():
        resultado[f"previsao_{nome}"] = valores

    resultado["modelo_selecionado_validacao"] = melhor_modelo

    salvar_tabela(
        resultado,
        "previsoes_teste.csv",
    )


def salvar_metadados_avaliacao(
    melhor_modelo,
    metricas_validacao,
    metricas_teste,
):
    """Registra a seleção e os resultados da avaliação."""

    caminho = DIRETORIO_RESULTADOS / "metadados_avaliacao.json"

    dados = {
        "variavel_alvo": VARIAVEL_ALVO,
        "variaveis_preditivas": VARIAVEIS_PREDITIVAS,
        "criterio_selecao": "Menor MAE na validacao",
        "modelo_selecionado": melhor_modelo,
        "observacao": (
            "O modelo foi selecionado pelos resultados "
            "da validacao. O conjunto de teste foi usado "
            "somente para avaliacao final, sem alterar "
            "a selecao ou os parametros dos modelos."
        ),
        "resultados_validacao": (metricas_validacao.to_dict(orient="records")),
        "resultados_teste": (metricas_teste.to_dict(orient="records")),
    }

    with open(
        caminho,
        "w",
        encoding="utf-8",
    ) as arquivo:
        json.dump(
            dados,
            arquivo,
            ensure_ascii=False,
            indent=4,
            allow_nan=False,
        )

    print(f"Metadados salvos: {caminho}")


# ============================================================
# ANÁLISE DOS ERROS
# ============================================================


def preparar_analise_erros(
    teste,
    previsoes_teste,
    melhor_modelo,
):
    """Organiza os resíduos do modelo escolhido."""

    analise = teste.copy().reset_index(drop=True)

    analise["cpc_previsto"] = previsoes_teste[melhor_modelo]

    analise["residuo"] = analise[VARIAVEL_ALVO] - analise["cpc_previsto"]

    analise["erro_absoluto"] = analise["residuo"].abs()

    analise["modelo"] = melhor_modelo

    return analise


def analisar_erros_por_grupo(analise):
    """
    Calcula os erros do modelo selecionado por categorias.

    São considerados somente grupos com pelo menos
    MIN_AMOSTRAS_GRUPO registros.
    """

    resultados = []

    for coluna in COLUNAS_ANALISE_GRUPO:
        grupos = analise.groupby(
            coluna,
            dropna=False,
        )

        for categoria, grupo in grupos:
            if len(grupo) < MIN_AMOSTRAS_GRUPO:
                continue

            metricas = calcular_metricas(
                grupo[VARIAVEL_ALVO].values,
                grupo["cpc_previsto"].values,
                "modelo_selecionado",
            )

            resultados.append(
                {
                    "variavel": coluna,
                    "categoria": (
                        "Não informado" if pd.isna(categoria) else str(categoria)
                    ),
                    "quantidade": len(grupo),
                    "mae": metricas["mae"],
                    "rmse": metricas["rmse"],
                    "r2": metricas["r2"],
                    "erro_medio": metricas["erro_medio"],
                }
            )

    resultado = pd.DataFrame(resultados)

    if not resultado.empty:
        resultado = resultado.sort_values(
            by=["variavel", "mae"],
            ascending=[True, False],
        )

    return resultado


def salvar_casos_com_maior_erro(analise):
    """Salva os 20 casos com maior erro absoluto."""

    colunas = [
        COLUNA_CURSO,
        COLUNA_INSTITUICAO,
        "area",
        "grau",
        "uf",
        VARIAVEL_ALVO,
        "cpc_previsto",
        "residuo",
        "erro_absoluto",
    ]

    maiores_erros = analise.sort_values(
        by="erro_absoluto",
        ascending=False,
    ).head(20)

    salvar_tabela(
        maiores_erros[colunas],
        "maiores_erros_previsao.csv",
    )


# ============================================================
# GRÁFICOS
# ============================================================


def gerar_grafico_comparacao(
    metricas,
    coluna,
    titulo,
    eixo_y,
    nome_arquivo,
):
    """Gera gráfico comparativo de uma métrica."""

    dados = metricas.sort_values(
        by=coluna,
        ascending=(coluna != "r2"),
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    barras = ax.bar(
        dados["modelo"],
        dados[coluna],
    )

    ax.set_title(titulo)
    ax.set_ylabel(eixo_y)
    ax.set_xlabel("Modelo")
    ax.tick_params(
        axis="x",
        rotation=20,
    )

    for barra in barras:
        altura = barra.get_height()

        ax.annotate(
            f"{altura:.4f}",
            (
                barra.get_x() + barra.get_width() / 2,
                altura,
            ),
            ha="center",
            va="bottom",
            fontsize=9,
        )

    ax.grid(
        axis="y",
        alpha=0.3,
    )

    fig.tight_layout()

    caminho = DIRETORIO_GRAFICOS / nome_arquivo

    fig.savefig(
        caminho,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Gráfico salvo: {caminho}")


def gerar_grafico_real_vs_previsto(
    analise,
    melhor_modelo,
):
    """Compara os valores reais e previstos do CPC."""

    fig, ax = plt.subplots(figsize=(8, 6))

    y_real = analise[VARIAVEL_ALVO]
    y_previsto = analise["cpc_previsto"]

    ax.scatter(
        y_real,
        y_previsto,
        alpha=0.6,
    )

    minimo = min(
        y_real.min(),
        y_previsto.min(),
    )

    maximo = max(
        y_real.max(),
        y_previsto.max(),
    )

    if minimo == maximo:
        minimo -= 0.1
        maximo += 0.1

    ax.plot(
        [minimo, maximo],
        [minimo, maximo],
        linestyle="--",
    )

    ax.set_title(f"CPC real vs. previsto - {melhor_modelo}")

    ax.set_xlabel("CPC real")
    ax.set_ylabel("CPC previsto")

    ax.grid(alpha=0.3)

    fig.tight_layout()

    caminho = DIRETORIO_GRAFICOS / "cpc_real_vs_previsto.png"

    fig.savefig(
        caminho,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Gráfico salvo: {caminho}")


def gerar_grafico_distribuicao_erros(analise):
    """Exibe a distribuição dos resíduos de previsão."""

    fig, ax = plt.subplots(figsize=(8, 6))

    ax.hist(
        analise["residuo"],
        bins=25,
        edgecolor="black",
    )

    ax.axvline(
        0,
        linestyle="--",
    )

    ax.set_title("Distribuição dos erros de previsão")
    ax.set_xlabel("Resíduo (CPC real - CPC previsto)")
    ax.set_ylabel("Quantidade de cursos")

    ax.grid(
        axis="y",
        alpha=0.3,
    )

    fig.tight_layout()

    caminho = DIRETORIO_GRAFICOS / "distribuicao_erros_previsao.png"

    fig.savefig(
        caminho,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Gráfico salvo: {caminho}")


def gerar_grafico_residuos(analise):
    """Verifica a distribuição dos resíduos em relação às previsões."""

    fig, ax = plt.subplots(figsize=(8, 6))

    ax.scatter(
        analise["cpc_previsto"],
        analise["residuo"],
        alpha=0.6,
    )

    ax.axhline(
        0,
        linestyle="--",
    )

    ax.set_title("Resíduos em relação ao CPC previsto")
    ax.set_xlabel("CPC previsto")
    ax.set_ylabel("Resíduo")

    ax.grid(alpha=0.3)

    fig.tight_layout()

    caminho = DIRETORIO_GRAFICOS / "residuos_vs_previstos.png"

    fig.savefig(
        caminho,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Gráfico salvo: {caminho}")


def gerar_grafico_mae_por_area(analise_grupos):
    """Compara o MAE entre as áreas com amostra suficiente."""

    if analise_grupos.empty:
        print("Não há grupos suficientes para gerar o gráfico de MAE por área.")
        return

    dados = analise_grupos[analise_grupos["variavel"] == "area"].copy()

    if dados.empty:
        print("Não há dados suficientes para gerar o gráfico de MAE por área.")
        return

    dados = (
        dados.sort_values(
            by="mae",
            ascending=False,
        )
        .head(15)
        .sort_values(
            by="mae",
            ascending=True,
        )
    )

    fig, ax = plt.subplots(figsize=(10, 7))

    barras = ax.barh(
        dados["categoria"],
        dados["mae"],
    )

    ax.set_title("MAE do modelo selecionado por área")

    ax.set_xlabel("Erro absoluto médio (MAE)")
    ax.set_ylabel("Área")

    for barra in barras:
        largura = barra.get_width()

        ax.annotate(
            f"{largura:.4f}",
            (
                largura,
                barra.get_y() + barra.get_height() / 2,
            ),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
        )

    ax.grid(
        axis="x",
        alpha=0.3,
    )

    fig.tight_layout()

    caminho = DIRETORIO_GRAFICOS / "mae_por_area.png"

    fig.savefig(
        caminho,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Gráfico salvo: {caminho}")


# ============================================================
# ORIENTAÇÕES PARA A DISCUSSÃO DO TRABALHO
# ============================================================


def salvar_orientacoes_artigo():
    """
    Salva pontos de atenção metodológicos para a discussão
    dos resultados e dos impactos do modelo no artigo.
    """

    conteudo = """
CONSIDERAÇÕES PARA A DISCUSSÃO DO PROJETO

1. Interpretação das previsões
O modelo estima o CPC contínuo a partir das características
dos cursos e das instituições. A previsão não representa
um resultado oficial do MEC/INEP.

2. Generalização
A separação dos dados por instituição permite avaliar o
desempenho em instituições que não participaram do treinamento.
Os resultados devem ser interpretados considerando esse cenário.

3. Limitações dos dados
A base utilizada contém cursos com CPC contínuo disponível.
A exclusão dos registros sem CPC pode introduzir viés na amostra.
Além disso, as variáveis utilizadas não representam todos os
fatores que podem influenciar a qualidade de um curso.

4. Interpretação das relações
Os resultados mostram associações preditivas entre as
características disponíveis e o CPC. Não permitem afirmar
que uma característica causa aumento ou redução do CPC.

5. Possíveis impactos e uso responsável
As previsões não devem ser utilizadas isoladamente para
ranquear, penalizar ou tomar decisões automáticas sobre cursos
ou instituições. Elas devem ser interpretadas como apoio
analítico, considerando as limitações dos dados e os erros
observados.

6. Análise de desempenho por grupos
A análise por área, grau, UF e categoria administrativa ajuda
a identificar grupos nos quais os erros são maiores. As
diferenças devem ser discutidas com cautela, considerando
também a quantidade de observações em cada grupo.

7. Comparação dos modelos
O baseline representa uma referência simples. É importante
verificar se os modelos de regressão realmente apresentam
melhoria em relação a essa referência, principalmente na
métrica MAE.

Esses pontos devem ser confrontados com os resultados reais
obtidos na avaliação antes de serem incorporados ao artigo.
"""

    caminho = DIRETORIO_RESULTADOS / "orientacoes_discussao_artigo.txt"

    with open(
        caminho,
        "w",
        encoding="utf-8",
    ) as arquivo:
        arquivo.write(conteudo.strip())

    print(f"Orientações salvas: {caminho}")


# ============================================================
# EXECUÇÃO PRINCIPAL
# ============================================================


def main():

    print("=" * 70)
    print("ETAPA 3 - AVALIAÇÃO E COMPARAÇÃO DOS MODELOS")
    print("=" * 70)

    DIRETORIO_RESULTADOS.mkdir(
        parents=True,
        exist_ok=True,
    )

    DIRETORIO_GRAFICOS.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # 1. Carregamento dos metadados e das partições
    # --------------------------------------------------------

    print("\nCarregando arquivos...")

    carregar_metadados()

    treinamento = carregar_particao(
        "dados_treinamento.csv",
        "treinamento",
    )

    validacao = carregar_particao(
        "dados_validacao.csv",
        "validacao",
    )

    teste = carregar_particao(
        "dados_teste.csv",
        "teste",
    )

    verificar_particoes(
        treinamento,
        validacao,
        teste,
    )

    print(f"Treinamento: {len(treinamento)} registros")
    print(f"Validação: {len(validacao)} registros")
    print(f"Teste: {len(teste)} registros")

    # --------------------------------------------------------
    # 2. Carregamento dos modelos
    # --------------------------------------------------------

    modelos = carregar_modelos()

    # --------------------------------------------------------
    # 3. Avaliação na validação
    # --------------------------------------------------------

    print("\n" + "-" * 70)
    print("AVALIAÇÃO DOS MODELOS NA VALIDAÇÃO")
    print("-" * 70)

    metricas_validacao, _previsoes_validacao = avaliar_modelos(
        modelos,
        validacao,
    )

    metricas_validacao = metricas_validacao.sort_values(
        by="mae",
        ascending=True,
    )

    print("\nResultados da validação:")
    print(
        metricas_validacao.to_string(
            index=False,
            float_format=lambda valor: f"{valor:.4f}",
        )
    )

    salvar_tabela(
        metricas_validacao,
        "metricas_validacao.csv",
    )

    # --------------------------------------------------------
    # 4. Seleção do melhor algoritmo pela validação
    # --------------------------------------------------------

    print("\n" + "-" * 70)
    print("SELEÇÃO DO MODELO")
    print("-" * 70)

    melhor_modelo = selecionar_modelo(
        metricas_validacao,
    )

    # --------------------------------------------------------
    # 5. Avaliação final no conjunto de teste
    # --------------------------------------------------------

    print("\n" + "-" * 70)
    print("AVALIAÇÃO FINAL NO CONJUNTO DE TESTE")
    print("-" * 70)

    print(
        "\nA seleção já foi realizada usando a validação. "
        "O teste será utilizado somente para avaliação final."
    )

    metricas_teste, previsoes_teste = avaliar_modelos(
        modelos,
        teste,
    )

    metricas_teste["selecionado_pela_validacao"] = (
        metricas_teste["modelo"] == melhor_modelo
    )

    print("\nResultados do teste:")
    print(
        metricas_teste.to_string(
            index=False,
            float_format=lambda valor: f"{valor:.4f}",
        )
    )

    salvar_tabela(
        metricas_teste,
        "metricas_teste.csv",
    )

    # --------------------------------------------------------
    # 6. Salvamento das previsões
    # --------------------------------------------------------

    salvar_previsoes_teste(
        teste,
        previsoes_teste,
        melhor_modelo,
    )

    # --------------------------------------------------------
    # 7. Análise de erros do modelo selecionado
    # --------------------------------------------------------

    print("\n" + "-" * 70)
    print("ANÁLISE DOS ERROS")
    print("-" * 70)

    analise_erros = preparar_analise_erros(
        teste,
        previsoes_teste,
        melhor_modelo,
    )

    metricas_modelo_selecionado = calcular_metricas(
        analise_erros[VARIAVEL_ALVO].values,
        analise_erros["cpc_previsto"].values,
        melhor_modelo,
    )

    print("\nDesempenho do modelo selecionado no teste:")

    for metrica, valor in metricas_modelo_selecionado.items():
        if metrica != "modelo":
            print(f"{metrica.upper()}: {valor:.4f}")

    analise_grupos = analisar_erros_por_grupo(
        analise_erros,
    )

    if not analise_grupos.empty:
        salvar_tabela(
            analise_grupos,
            "analise_erros_por_grupo.csv",
        )
    else:
        print(
            "Não foram encontrados grupos com a quantidade "
            "mínima de observações para análise."
        )

    salvar_casos_com_maior_erro(
        analise_erros,
    )

    # --------------------------------------------------------
    # 8. Gráficos comparativos
    # --------------------------------------------------------

    print("\n" + "-" * 70)
    print("GERAÇÃO DOS GRÁFICOS")
    print("-" * 70)

    gerar_grafico_comparacao(
        metricas_validacao,
        "mae",
        "Comparação dos modelos - Validação (MAE)",
        "Erro absoluto médio",
        "comparacao_mae_validacao.png",
    )

    gerar_grafico_comparacao(
        metricas_teste,
        "mae",
        "Comparação dos modelos - Teste (MAE)",
        "Erro absoluto médio",
        "comparacao_mae_teste.png",
    )

    gerar_grafico_comparacao(
        metricas_teste,
        "rmse",
        "Comparação dos modelos - Teste (RMSE)",
        "Raiz do erro quadrático médio",
        "comparacao_rmse_teste.png",
    )

    gerar_grafico_comparacao(
        metricas_teste,
        "r2",
        "Comparação dos modelos - Teste (R²)",
        "Coeficiente de determinação",
        "comparacao_r2_teste.png",
    )

    gerar_grafico_real_vs_previsto(
        analise_erros,
        melhor_modelo,
    )

    gerar_grafico_distribuicao_erros(
        analise_erros,
    )

    gerar_grafico_residuos(
        analise_erros,
    )

    gerar_grafico_mae_por_area(
        analise_grupos,
    )

    # --------------------------------------------------------
    # 9. Salvamento dos metadados e orientações
    # --------------------------------------------------------

    salvar_metadados_avaliacao(
        melhor_modelo,
        metricas_validacao,
        metricas_teste,
    )

    salvar_orientacoes_artigo()

    # --------------------------------------------------------
    # 10. Encerramento
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("ETAPA 3 CONCLUÍDA")
    print("=" * 70)

    print(f"\nModelo selecionado pela validação: {melhor_modelo}")

    print("\nOs quatro modelos foram avaliados no conjunto de teste.")

    print("A seleção do modelo não foi alterada pelos resultados do teste.")

    print(f"\nResultados disponíveis em: {DIRETORIO_RESULTADOS}")

    print("\nProcesso de avaliação finalizado.")


if __name__ == "__main__":
    main()
