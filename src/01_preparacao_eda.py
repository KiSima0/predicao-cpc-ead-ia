import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# =============================================================================
# 1. CONFIGURAÇÕES GERAIS E REPRODUTIBILIDADE
# =============================================================================

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# O script está em <raiz>/src/. Portanto, parents[1] aponta para a raiz.
RAIZ_PROJETO = Path(__file__).resolve().parents[1]

ARQUIVO_CURSOS = RAIZ_PROJETO / "dados" / "raw" / "cursos_ead_avaliados.csv"
ARQUIVO_INSTITUICOES = RAIZ_PROJETO / "dados" / "raw" / "instituicoes_ead.csv"

PASTA_PROCESSADOS = RAIZ_PROJETO / "dados" / "processed"
PASTA_GRAFICOS = RAIZ_PROJETO / "graficos"
ARQUIVO_SAIDA = PASTA_PROCESSADOS / "dados_limpos_cpc.csv"

# Cria as pastas de saída caso ainda não existam.
PASTA_PROCESSADOS.mkdir(parents=True, exist_ok=True)
PASTA_GRAFICOS.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", palette="deep")
pd.set_option("display.max_columns", 100)
pd.set_option("display.width", 160)


# =============================================================================
# 2. LEITURA DOS ARQUIVOS E VERIFICAÇÕES INICIAIS
# =============================================================================


def ler_dados() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Lê os dois CSVs e verifica se os arquivos e colunas essenciais existem."""
    for caminho in (ARQUIVO_CURSOS, ARQUIVO_INSTITUICOES):
        if not caminho.exists():
            raise FileNotFoundError(
                f"Arquivo não encontrado: {caminho}\n"
                "Confira se os CSVs estão dentro de dados/raw/."
            )

    cursos = pd.read_csv(ARQUIVO_CURSOS)
    instituicoes = pd.read_csv(ARQUIVO_INSTITUICOES)

    colunas_cursos = {
        "codigo_curso",
        "instituicao",
        "area",
        "grau",
        "ano_avaliacao",
        "categoria_administrativa",
        "uf",
        "cpc_continuo",
    }

    colunas_instituicoes = {
        "codigo_ies",
        "nome",
        "organizacao_academica",
        "categoria_administrativa",
        "uf",
    }

    faltantes_cursos = colunas_cursos.difference(cursos.columns)
    faltantes_instituicoes = colunas_instituicoes.difference(instituicoes.columns)

    if faltantes_cursos:
        raise ValueError(
            f"Colunas ausentes no CSV de cursos: {sorted(faltantes_cursos)}"
        )
    if faltantes_instituicoes:
        raise ValueError(
            f"Colunas ausentes no CSV de instituições: {sorted(faltantes_instituicoes)}"
        )

    print("\n" + "=" * 78)
    print("ETAPA 1 — LEITURA DOS DADOS")
    print("=" * 78)
    print(f"Cursos:       {cursos.shape[0]:,} linhas e {cursos.shape[1]} colunas")
    print(
        f"Instituições: {instituicoes.shape[0]:,} linhas e {instituicoes.shape[1]} colunas"
    )
    print("\nColunas do arquivo de cursos:")
    print(cursos.columns.tolist())
    print("\nColunas do arquivo de instituições:")
    print(instituicoes.columns.tolist())

    return cursos, instituicoes


# =============================================================================
# 3. INTEGRAÇÃO DOS ARQUIVOS (MERGE)
# =============================================================================


def integrar_dados(cursos: pd.DataFrame, instituicoes: pd.DataFrame) -> pd.DataFrame:
    """Integra os cursos às informações de suas instituições."""

    if instituicoes["codigo_ies"].isna().any():
        raise ValueError("Existem instituições sem codigo_ies.")

    if instituicoes["codigo_ies"].duplicated().any():
        raise ValueError("Existem códigos de instituição duplicados.")

    if instituicoes["nome"].duplicated().any():
        duplicados = (
            instituicoes.loc[instituicoes["nome"].duplicated(keep=False), "nome"]
            .dropna()
            .unique()
        )

        raise ValueError(
            f"Existem nomes de instituições duplicados: {duplicados[:10].tolist()}"
        )

    instituicoes_merge = instituicoes[
        [
            "codigo_ies",
            "nome",
            "organizacao_academica",
            "categoria_administrativa",
            "uf",
        ]
    ].copy()

    dados = cursos.merge(
        instituicoes_merge,
        how="left",
        left_on="instituicao",
        right_on="nome",
        validate="many_to_one",
        indicator=True,
        suffixes=("_curso", "_ies"),
    )

    nao_encontradas = dados.loc[dados["_merge"] == "left_only", "instituicao"]

    if not nao_encontradas.empty:
        exemplos = nao_encontradas.drop_duplicates().head(10).tolist()

        raise ValueError(
            f"{nao_encontradas.nunique()} instituições não foram encontradas "
            f"no cruzamento. Exemplos: {exemplos}"
        )

    cat_curso = dados["categoria_administrativa_curso"]
    cat_ies = dados["categoria_administrativa_ies"]

    divergencia_categoria = cat_curso.notna() & cat_ies.notna() & cat_curso.ne(cat_ies)

    divergencia_uf = (
        dados["uf_curso"].notna()
        & dados["uf_ies"].notna()
        & dados["uf_curso"].ne(dados["uf_ies"])
    )

    dados["uf_final"] = dados["uf_curso"]

    dados["categoria_administrativa_final"] = dados[
        "categoria_administrativa_curso"
    ].combine_first(dados["categoria_administrativa_ies"])

    print("\n" + "=" * 78)
    print("ETAPA 2 — INTEGRAÇÃO")
    print("=" * 78)
    print(f"Linhas após o merge: {len(dados):,}")
    print(f"Instituições identificadas: {dados['codigo_ies'].nunique():,}")
    print(
        f"Cursos sem correspondência institucional: {int((dados['_merge'] == 'left_only').sum()):,}"
    )
    print(
        f"Divergências de categoria administrativa: {int(divergencia_categoria.sum()):,}"
    )
    print(f"Divergências de UF entre os arquivos: {int(divergencia_uf.sum()):,}")

    return dados


# =============================================================================
# 4. FILTRO DA VARIÁVEL-ALVO E SELEÇÃO DAS VARIÁVEIS PERMITIDAS
# =============================================================================


def selecionar_variaveis(dados: pd.DataFrame) -> pd.DataFrame:
    """Seleciona os cursos com CPC disponível e mantém as variáveis do estudo.

    Os códigos do curso e da instituição são preservados para identificação
    e agrupamento dos registros, sem participação como variáveis preditoras.
    """
    quantidade_inicial = len(dados)

    # Converte a variável-alvo para numérico; valores não conversíveis viram NaN.
    dados["cpc_continuo"] = pd.to_numeric(dados["cpc_continuo"], errors="coerce")

    # Exclui todos os cursos sem CPC contínuo.
    dados = dados.loc[dados["cpc_continuo"].notna()].copy()

    # Checagem da escala descrita no planejamento.
    fora_da_escala = ~dados["cpc_continuo"].between(0, 5)
    if fora_da_escala.any():
        raise ValueError(
            f"Foram encontrados {int(fora_da_escala.sum())} CPCs fora da escala 0–5. "
            "Verifique a origem dos dados antes de prosseguir."
        )

    # Variáveis preditoras autorizadas no planejamento:
    # - área de avaliação;
    # - grau acadêmico;
    # - ano da avaliação;
    # - categoria administrativa;
    # - UF do curso;
    # - organização acadêmica da instituição.

    # Os identificadores são mantidos para rastreamento e agrupamento.
    colunas_finais = [
        "codigo_curso",
        "codigo_ies",
        "instituicao",
        "area",
        "grau",
        "ano_avaliacao",
        "categoria_administrativa_final",
        "uf_final",
        "organizacao_academica",
        "cpc_continuo",
    ]
    dados = dados[colunas_finais].copy()

    dados = dados.rename(
        columns={
            "categoria_administrativa_final": "categoria_administrativa",
            "uf_final": "uf",
        }
    )

    # Padroniza textos: remove espaços extras e transforma strings vazias em NaN.
    colunas_texto = [
        "codigo_curso",
        "codigo_ies",
        "instituicao",
        "area",
        "grau",
        "categoria_administrativa",
        "uf",
        "organizacao_academica",
    ]

    for coluna in colunas_texto:
        dados[coluna] = dados[coluna].astype("string").str.strip().replace("", pd.NA)

    # Tipos numéricos explícitos.
    dados["ano_avaliacao"] = pd.to_numeric(dados["ano_avaliacao"], errors="coerce")
    dados["cpc_continuo"] = pd.to_numeric(dados["cpc_continuo"], errors="coerce")

    # Lista de exclusão explícita para documentar e proteger contra vazamento.
    # Essas colunas não entram no arquivo final.
    colunas_proibidas = {
        "enade_continuo",
        "enade_faixa",
        "cpc_faixa",
        "igc_continuo",
        "igc_faixa",
        "matriculas_ead_censo_2024",
        "participantes_enade",
    }
    presentes_proibidas = colunas_proibidas.intersection(dados.columns)
    if presentes_proibidas:
        raise AssertionError(
            f"Variáveis proibidas presentes na seleção final: {presentes_proibidas}"
        )

    # Confirma que o conjunto exportado contém exatamente os campos definidos.
    esperadas = {
        "codigo_curso",
        "codigo_ies",
        "instituicao",
        "area",
        "grau",
        "ano_avaliacao",
        "categoria_administrativa",
        "uf",
        "organizacao_academica",
        "cpc_continuo",
    }

    if set(dados.columns) != esperadas:
        raise AssertionError(
            "A seleção de colunas não corresponde ao esquema esperado."
        )

    print("\n" + "=" * 78)
    print("ETAPA 3 — FILTRO DO CPC E SELEÇÃO")
    print("=" * 78)
    print(f"Registros antes do filtro: {quantidade_inicial:,}")
    print(f"Registros com CPC contínuo: {len(dados):,}")
    print(
        f"Registros removidos por CPC ausente/inválido: {quantidade_inicial - len(dados):,}"
    )
    print(
        f"Intervalo observado de CPC: {dados['cpc_continuo'].min():.3f} a {dados['cpc_continuo'].max():.3f}"
    )
    print("\nColunas exportadas:")
    print(dados.columns.tolist())
    print(
        "\nNota: participantes_enade foi excluída. Apesar de estar preenchida no "
        "CSV de cursos, o planejamento condiciona seu uso à reconciliação com "
        "a fonte oficial, que não foi fornecida entre os arquivos deste trabalho."
    )

    return dados


# =============================================================================
# 5. TRATAMENTO DE VALORES AUSENTES E TIPOS
# =============================================================================


def tratar_ausentes(dados: pd.DataFrame) -> pd.DataFrame:
    """
    Trata ausências sem calcular estatísticas a partir do alvo.

    Para preservar a informação e evitar decisões irreversíveis nesta etapa,
    variáveis categóricas ausentes recebem a categoria explícita 'Não informado'.
    Ano da avaliação ausente é removido, pois não há imputação defensável sem
    informação adicional. CPC ausente é removido por ser a variável-alvo.
    """
    dados = dados.copy()

    ausentes_antes = dados.isna().sum()
    print("\n" + "=" * 78)
    print("ETAPA 4 — DIAGNÓSTICO DE VALORES AUSENTES")
    print("=" * 78)
    print(
        ausentes_antes[ausentes_antes > 0].to_string()
        if ausentes_antes.any()
        else "Nenhum valor ausente."
    )

    # O CPC é indispensável: não se imputa variável-alvo.
    dados = dados.dropna(subset=["cpc_continuo"])

    # Ano é numérico e essencial para representar o ciclo avaliativo.
    quantidade_ano_ausente = int(dados["ano_avaliacao"].isna().sum())
    if quantidade_ano_ausente:
        warnings.warn(
            f"{quantidade_ano_ausente} registros removidos por ano_avaliacao ausente."
        )
        dados = dados.dropna(subset=["ano_avaliacao"])

    # Ausências categóricas são mantidas como categoria identificável.
    colunas_categoricas = [
        "area",
        "grau",
        "categoria_administrativa",
        "uf",
        "organizacao_academica",
    ]
    for coluna in colunas_categoricas:
        dados[coluna] = dados[coluna].fillna("Não informado")

    # Confere os identificadores utilizados no experimento.
    for coluna in ["codigo_curso", "codigo_ies"]:
        dados[coluna] = dados[coluna].astype("string").str.strip().replace("", pd.NA)

        if dados[coluna].isna().any():
            raise ValueError(f"Existem registros sem identificador em {coluna}.")

    if dados["codigo_curso"].duplicated().any():
        raise ValueError("Existem códigos de curso duplicados na base.")

    if dados["codigo_ies"].nunique() == 0:
        raise ValueError("Nenhuma instituição foi identificada.")

    dados["ano_avaliacao"] = dados["ano_avaliacao"].astype("int64").astype("string")

    dados["cpc_continuo"] = dados["cpc_continuo"].astype("float64")

    if dados.isna().any().any():
        raise AssertionError("Ainda existem valores ausentes após o tratamento.")

    print("\nValores ausentes após tratamento:")
    print(dados.isna().sum().to_string())
    print(f"\nRegistros após tratamento: {len(dados):,}")

    return dados


# =============================================================================
# 6. CODIFICAÇÃO: PREPARAÇÃO SEM VAZAMENTO DE DADOS
# =============================================================================


def criar_preprocessador_one_hot():
    """Prepara as variáveis categóricas para os modelos."""

    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder
    from sklearn.pipeline import Pipeline
    from sklearn.impute import SimpleImputer

    categoricas = [
        "area",
        "grau",
        "ano_avaliacao",
        "categoria_administrativa",
        "uf",
        "organizacao_academica",
    ]

    pipeline_categoricas = Pipeline(
        steps=[
            ("imputacao", SimpleImputer(strategy="most_frequent")),
            ("one_hot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[("categoricas", pipeline_categoricas, categoricas)],
        remainder="drop",
    )


# =============================================================================
# 7. ANÁLISE EXPLORATÓRIA (EDA) E SALVAMENTO DOS GRÁFICOS
# =============================================================================


def salvar_grafico(nome_arquivo: str) -> None:
    """Aplica acabamento, salva a figura em PNG e fecha para liberar memória."""
    caminho = PASTA_GRAFICOS / nome_arquivo
    plt.tight_layout()
    plt.savefig(caminho, dpi=300, bbox_inches="tight")
    print(f"Gráfico salvo: {caminho.relative_to(RAIZ_PROJETO)}")
    plt.close()


def executar_eda(dados: pd.DataFrame) -> None:
    """Gera gráficos descritivos da variável-alvo e de grupos relevantes."""
    print("\n" + "=" * 78)
    print("ETAPA 5 — ANÁLISE EXPLORATÓRIA (EDA)")
    print("=" * 78)

    print("\nEstatísticas descritivas do CPC:")
    print(dados["cpc_continuo"].describe().round(3).to_string())

    # 7.1 Distribuição da variável-alvo.
    plt.figure(figsize=(10, 6))
    sns.histplot(data=dados, x="cpc_continuo", bins=30, kde=True, color="steelblue")
    plt.axvline(
        dados["cpc_continuo"].mean(),
        color="darkred",
        linestyle="--",
        label=f"Média = {dados['cpc_continuo'].mean():.2f}",
    )
    plt.axvline(
        dados["cpc_continuo"].median(),
        color="darkgreen",
        linestyle=":",
        label=f"Mediana = {dados['cpc_continuo'].median():.2f}",
    )
    plt.title("Distribuição do CPC contínuo dos cursos EAD")
    plt.xlabel("CPC contínuo (0 a 5)")
    plt.ylabel("Quantidade de cursos")
    plt.legend()
    salvar_grafico("distribuicao_cpc_continuo.png")

    # 7.2 CPC por categoria administrativa.
    ordem_categoria = (
        dados.groupby("categoria_administrativa")["cpc_continuo"]
        .median()
        .sort_values()
        .index
    )
    plt.figure(figsize=(13, 7))
    sns.boxplot(
        data=dados,
        x="categoria_administrativa",
        y="cpc_continuo",
        order=ordem_categoria,
    )
    plt.title("Distribuição do CPC por categoria administrativa")
    plt.xlabel("Categoria administrativa")
    plt.ylabel("CPC contínuo")
    plt.xticks(rotation=35, ha="right")
    salvar_grafico("cpc_por_categoria_administrativa.png")

    # 7.3 CPC por grau acadêmico.
    ordem_grau = dados.groupby("grau")["cpc_continuo"].median().sort_values().index
    plt.figure(figsize=(9, 6))
    sns.boxplot(data=dados, x="grau", y="cpc_continuo", order=ordem_grau)
    plt.title("Distribuição do CPC por grau acadêmico")
    plt.xlabel("Grau acadêmico")
    plt.ylabel("CPC contínuo")
    salvar_grafico("cpc_por_grau_academico.png")

    # 7.4 CPC por ano de avaliação.
    plt.figure(figsize=(9, 6))
    sns.boxplot(data=dados, x="ano_avaliacao", y="cpc_continuo")
    plt.title("Distribuição do CPC por ano de avaliação")
    plt.xlabel("Ano da avaliação")
    plt.ylabel("CPC contínuo")
    salvar_grafico("cpc_por_ano_avaliacao.png")

    print("\nCPC por ano de avaliação:")

    resumo_ano = (
        dados.groupby("ano_avaliacao")["cpc_continuo"]
        .agg(quantidade="count", media="mean", mediana="median", desvio_padrao="std")
        .round(3)
    )

    print(resumo_ano.to_string())

    # Tabelas-resumo no terminal para apoiar a documentação da EDA.
    print("\nCPC por categoria administrativa (média, mediana e quantidade):")
    resumo_categoria = (
        dados.groupby("categoria_administrativa")["cpc_continuo"]
        .agg(quantidade="count", media="mean", mediana="median", desvio_padrao="std")
        .round(3)
    )
    print(resumo_categoria.to_string())

    print("\nCPC por grau acadêmico (média, mediana e quantidade):")
    resumo_grau = (
        dados.groupby("grau")["cpc_continuo"]
        .agg(quantidade="count", media="mean", mediana="median", desvio_padrao="std")
        .round(3)
    )
    print(resumo_grau.to_string())


# =============================================================================
# 8. EXPORTAÇÃO DA BASE TRATADA
# =============================================================================


def exportar_dados(dados: pd.DataFrame) -> None:
    """Exporta a base preparada para a etapa de treinamento."""
    ordem_colunas = [
        "codigo_curso",
        "codigo_ies",
        "instituicao",
        "area",
        "grau",
        "ano_avaliacao",
        "categoria_administrativa",
        "uf",
        "organizacao_academica",
        "cpc_continuo",
    ]
    dados_saida = dados[ordem_colunas].copy()

    assert dados_saida["codigo_curso"].is_unique

    assert dados_saida[["codigo_curso", "codigo_ies"]].notna().all().all()

    # Verificação final de segurança: nenhum campo proibido pode ser exportado.
    proibidas = {
        "enade_continuo",
        "enade_faixa",
        "cpc_faixa",
        "igc_continuo",
        "igc_faixa",
        "matriculas_ead_censo_2024",
        "participantes_enade",
    }
    assert not (proibidas & set(dados_saida.columns)), (
        "A exportação contém variável proibida."
    )
    assert dados_saida["cpc_continuo"].notna().all()
    assert dados_saida["cpc_continuo"].between(0, 5).all()

    dados_saida.to_csv(ARQUIVO_SAIDA, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 78)
    print("ETAPA 6 — EXPORTAÇÃO")
    print("=" * 78)
    print(f"Arquivo salvo em: {ARQUIVO_SAIDA}")
    print(
        f"Dimensão final: {dados_saida.shape[0]:,} linhas x {dados_saida.shape[1]} colunas"
    )
    print("\nAmostra da base exportada:")
    print(dados_saida.head().to_string(index=False))


# =============================================================================
# 9. EXECUÇÃO PRINCIPAL
# =============================================================================


def main() -> None:
    """Executa o fluxo completo, da leitura à exportação."""
    cursos, instituicoes = ler_dados()
    dados_integrados = integrar_dados(cursos, instituicoes)
    dados_selecionados = selecionar_variaveis(dados_integrados)
    dados_tratados = tratar_ausentes(dados_selecionados)
    executar_eda(dados_tratados)
    exportar_dados(dados_tratados)

    print("\n" + "=" * 78)
    print("PROCESSO CONCLUÍDO")
    print("=" * 78)
    print("A base limpa e os gráficos estão prontos.")
    print(
        "Próxima etapa: no arquivo 02_modelos.py, separar os grupos por "
        "instituição, ajustar o pré-processador somente no treino e então "
        "treinar/avaliar os modelos definidos no planejamento."
    )


if __name__ == "__main__":
    main()
