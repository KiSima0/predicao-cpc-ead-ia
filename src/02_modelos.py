import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor

# Caminhos do projeto
DIRETORIO_RAIZ = Path(__file__).resolve().parents[1]

ARQUIVO_BASE = DIRETORIO_RAIZ / "dados" / "processed" / "dados_limpos_cpc.csv"

DIRETORIO_PROCESSADOS = DIRETORIO_RAIZ / "dados" / "processed"
DIRETORIO_MODELOS = DIRETORIO_RAIZ / "modelos"


# Configurações da modelagem
VARIAVEIS_PREDITIVAS = [
    "area",
    "grau",
    "ano_avaliacao",
    "categoria_administrativa",
    "uf",
    "organizacao_academica",
]

VARIAVEL_ALVO = "cpc_continuo"
COLUNA_GRUPO = "codigo_ies"
COLUNA_IDENTIFICADORA = "codigo_curso"

TAMANHO_TESTE = 0.20
TAMANHO_VALIDACAO = 0.25

SEMENTE_TESTE = 42
SEMENTE_VALIDACAO = 43


def carregar_dados():
    """Carrega e valida a base preparada na etapa anterior."""

    print("\nCarregando dados preparados...")

    if not ARQUIVO_BASE.exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {ARQUIVO_BASE}")

    dados = pd.read_csv(ARQUIVO_BASE)

    colunas_obrigatorias = [
        COLUNA_IDENTIFICADORA,
        COLUNA_GRUPO,
        *VARIAVEIS_PREDITIVAS,
        VARIAVEL_ALVO,
    ]

    colunas_ausentes = [
        coluna for coluna in colunas_obrigatorias if coluna not in dados.columns
    ]

    if colunas_ausentes:
        raise ValueError(
            f"A base não possui todas as colunas necessárias: {colunas_ausentes}"
        )

    if dados.empty:
        raise ValueError("A base de dados está vazia.")

    if dados[[COLUNA_IDENTIFICADORA, COLUNA_GRUPO]].isna().any().any():
        raise ValueError("Existem cursos ou instituições sem identificador.")

    if dados[COLUNA_IDENTIFICADORA].duplicated().any():
        raise ValueError("Foram encontrados códigos de curso duplicados.")

    dados[VARIAVEL_ALVO] = pd.to_numeric(
        dados[VARIAVEL_ALVO],
        errors="coerce",
    )

    if dados[VARIAVEL_ALVO].isna().any():
        raise ValueError("A variável CPC possui valores ausentes ou não numéricos.")

    if not np.isfinite(dados[VARIAVEL_ALVO]).all():
        raise ValueError("A variável CPC possui valores infinitos ou inválidos.")

    quantidade_instituicoes = dados[COLUNA_GRUPO].nunique()

    if quantidade_instituicoes < 5:
        raise ValueError(
            "A quantidade de instituições é insuficiente "
            "para realizar as três partições."
        )

    print(f"Registros carregados: {len(dados)}")
    print(f"Instituições identificadas: {quantidade_instituicoes}")
    print(f"Variáveis preditivas: {len(VARIAVEIS_PREDITIVAS)}")

    return dados


def separar_dados(dados):
    """
    Divide os dados em treino, validação e teste.

    A separação é realizada por instituição para impedir
    que cursos da mesma instituição apareçam em partições diferentes.
    """

    print("\nSeparando os conjuntos de dados...")

    # Primeira divisão: desenvolvimento e teste
    separador_teste = GroupShuffleSplit(
        n_splits=1,
        test_size=TAMANHO_TESTE,
        random_state=SEMENTE_TESTE,
    )

    indices_desenvolvimento, indices_teste = next(
        separador_teste.split(
            dados[VARIAVEIS_PREDITIVAS],
            dados[VARIAVEL_ALVO],
            groups=dados[COLUNA_GRUPO],
        )
    )

    desenvolvimento = dados.iloc[indices_desenvolvimento].copy()

    teste = dados.iloc[indices_teste].copy()

    # Segunda divisão: treino e validação
    separador_validacao = GroupShuffleSplit(
        n_splits=1,
        test_size=TAMANHO_VALIDACAO,
        random_state=SEMENTE_VALIDACAO,
    )

    indices_treino, indices_validacao = next(
        separador_validacao.split(
            desenvolvimento[VARIAVEIS_PREDITIVAS],
            desenvolvimento[VARIAVEL_ALVO],
            groups=desenvolvimento[COLUNA_GRUPO],
        )
    )

    treinamento = desenvolvimento.iloc[indices_treino].copy()

    validacao = desenvolvimento.iloc[indices_validacao].copy()

    particoes = {
        "treinamento": treinamento,
        "validacao": validacao,
        "teste": teste,
    }

    # Verifica se alguma instituição aparece em mais de uma partição
    grupos_por_particao = {
        nome: set(particao[COLUNA_GRUPO].unique())
        for nome, particao in particoes.items()
    }

    nomes_particoes = list(grupos_por_particao.keys())

    for indice_a in range(len(nomes_particoes)):
        for indice_b in range(indice_a + 1, len(nomes_particoes)):
            nome_a = nomes_particoes[indice_a]
            nome_b = nomes_particoes[indice_b]

            grupos_em_comum = grupos_por_particao[nome_a] & grupos_por_particao[nome_b]

            if grupos_em_comum:
                raise RuntimeError(
                    "Foi identificada sobreposição de instituições "
                    f"entre {nome_a} e {nome_b}."
                )

    for nome, particao in particoes.items():
        if particao.empty:
            raise ValueError(f"A partição {nome} ficou vazia.")

    print("\nDistribuição dos dados:")

    for nome, particao in particoes.items():
        percentual = len(particao) / len(dados) * 100
        quantidade_grupos = particao[COLUNA_GRUPO].nunique()

        print(
            f"{nome.capitalize()}: "
            f"{len(particao)} registros "
            f"({percentual:.1f}%) | "
            f"{quantidade_grupos} instituições"
        )

    print(
        "\nVerificação concluída: nenhuma instituição aparece em mais de uma partição."
    )

    return treinamento, validacao, teste


def salvar_particoes(treinamento, validacao, teste):
    """Salva os conjuntos separados para a etapa de avaliação."""

    print("\nSalvando as partições...")

    DIRETORIO_PROCESSADOS.mkdir(
        parents=True,
        exist_ok=True,
    )

    particoes = {
        "dados_treinamento.csv": treinamento,
        "dados_validacao.csv": validacao,
        "dados_teste.csv": teste,
    }

    for nome_arquivo, particao in particoes.items():
        caminho = DIRETORIO_PROCESSADOS / nome_arquivo

        particao.to_csv(
            caminho,
            index=False,
            encoding="utf-8",
        )

        print(f"Arquivo salvo: {caminho}")


def criar_pipeline(modelo, remover_categoria_base=False):
    """
    Cria um pipeline com pré-processamento e modelo.

    O pré-processador será ajustado somente com os dados de treino.
    """

    codificador = OneHotEncoder(
        drop="first" if remover_categoria_base else None,
        handle_unknown="ignore",
    )

    processamento_categorico = Pipeline(
        steps=[
            (
                "imputador",
                SimpleImputer(strategy="most_frequent"),
            ),
            (
                "codificador",
                codificador,
            ),
        ]
    )

    pre_processador = ColumnTransformer(
        transformers=[
            (
                "categoricas",
                processamento_categorico,
                VARIAVEIS_PREDITIVAS,
            ),
        ],
        remainder="drop",
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessador", pre_processador),
            ("modelo", modelo),
        ]
    )

    return pipeline


def treinar_modelos(treinamento):
    """Treina os modelos definidos e salva os pipelines ajustados."""

    print("\nIniciando o treinamento dos modelos...")

    DIRETORIO_MODELOS.mkdir(
        parents=True,
        exist_ok=True,
    )

    X_treino = treinamento[VARIAVEIS_PREDITIVAS]
    y_treino = treinamento[VARIAVEL_ALVO]

    modelos = {
        "baseline_dummy": {
            "estimador": DummyRegressor(strategy="mean"),
            "remover_categoria_base": False,
        },
        "regressao_linear": {
            "estimador": LinearRegression(),
            "remover_categoria_base": True,
        },
        "arvore_decisao": {
            "estimador": DecisionTreeRegressor(
                random_state=42,
            ),
            "remover_categoria_base": False,
        },
        "random_forest": {
            "estimador": RandomForestRegressor(
                n_estimators=300,
                random_state=42,
                n_jobs=-1,
            ),
            "remover_categoria_base": False,
        },
    }

    modelos_treinados = []

    for nome, configuracao in modelos.items():
        print(f"\nTreinando: {nome}")

        pipeline = criar_pipeline(
            modelo=configuracao["estimador"],
            remover_categoria_base=configuracao["remover_categoria_base"],
        )

        pipeline.fit(X_treino, y_treino)

        caminho_modelo = DIRETORIO_MODELOS / f"{nome}.joblib"

        joblib.dump(
            pipeline,
            caminho_modelo,
        )

        modelos_treinados.append(nome)

        print(f"Modelo salvo: {caminho_modelo}")

    return modelos_treinados


def salvar_metadados(
    dados,
    treinamento,
    validacao,
    teste,
    modelos_treinados,
):
    """Salva informações sobre a divisão e os modelos treinados."""

    metadados = {
        "variavel_alvo": VARIAVEL_ALVO,
        "variaveis_preditivas": VARIAVEIS_PREDITIVAS,
        "coluna_agrupamento": COLUNA_GRUPO,
        "metodo_divisao": "GroupShuffleSplit em duas etapas",
        "proporcao_grupos_teste": TAMANHO_TESTE,
        "proporcao_grupos_validacao_no_desenvolvimento": (TAMANHO_VALIDACAO),
        "semente_teste": SEMENTE_TESTE,
        "semente_validacao": SEMENTE_VALIDACAO,
        "quantidade_registros": {
            "total": len(dados),
            "treinamento": len(treinamento),
            "validacao": len(validacao),
            "teste": len(teste),
        },
        "quantidade_instituicoes": {
            "total": int(dados[COLUNA_GRUPO].nunique()),
            "treinamento": int(treinamento[COLUNA_GRUPO].nunique()),
            "validacao": int(validacao[COLUNA_GRUPO].nunique()),
            "teste": int(teste[COLUNA_GRUPO].nunique()),
        },
        "modelos_treinados": modelos_treinados,
        "observacao": (
            "As proporcoes de registros podem diferir de 60/20/20, "
            "pois a divisao e realizada por grupos de instituicoes."
        ),
    }

    caminho_metadados = DIRETORIO_MODELOS / "metadados_modelagem.json"

    with open(
        caminho_metadados,
        "w",
        encoding="utf-8",
    ) as arquivo:
        json.dump(
            metadados,
            arquivo,
            ensure_ascii=False,
            indent=4,
        )

    print(f"\nMetadados salvos: {caminho_metadados}")


def main():
    print("=" * 70)
    print("ETAPA 2 - TREINAMENTO DOS MODELOS DE REGRESSÃO")
    print("=" * 70)

    dados = carregar_dados()

    treinamento, validacao, teste = separar_dados(dados)

    salvar_particoes(
        treinamento,
        validacao,
        teste,
    )

    modelos_treinados = treinar_modelos(treinamento)

    salvar_metadados(
        dados,
        treinamento,
        validacao,
        teste,
        modelos_treinados,
    )

    print("\n" + "=" * 70)
    print("ETAPA 2 CONCLUÍDA")
    print("=" * 70)

    print("\nModelos treinados:")
    for modelo in modelos_treinados:
        print(f"- {modelo}")

    print("\nOs conjuntos de treino, validação e teste foram salvos.")
    print("Os pipelines treinados estão disponíveis na pasta modelos.")
    print("\nPróxima etapa: avaliação e comparação dos modelos.")


if __name__ == "__main__":
    main()
