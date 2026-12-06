# Análise de Sentimento em Avaliações de Filmes

Modelo de classificação que analisa avaliações de filmes escritas por usuários e prevê se a opinião é positiva ou negativa.

## Equipe

| Integrante | Conta no GitHub | Responsabilidade inicial |
| --- | --- | --- |
| Kaick José Pita de Mendonça Lopes | [`@Kaickpl`](https://github.com/Kaickpl) | Liderança e organização do projeto |
| Marcelo Arthur | [`@mwrcelin`](https://github.com/mwrcelin) | | A definir |
| Vinicius Gabriel Santos Bezerra | [`@ViniGS2`](https://github.com/ViniGS2) | | A definir |
| Glauco Cordeiro Siqueira| [`@Glauco-Siq`](https://github.com/Glauco-Siq) | | A definir |
| Maria Gabriela Santos Melo| [`@gabigabi210`](https://github.com/gabigabi210)| | A definir |

## Sobre o Projeto

Todo dia milhares de pessoas escrevem opiniões sobre filmes em sites como IMDb, Letterboxd e Rotten Tomatoes. Ler tudo manualmente é inviável. Este projeto aplica técnicas de Processamento de Linguagem Natural (PLN) e Aprendizado de Máquina para automatizar essa leitura: dado o texto de uma avaliação, o modelo classifica o sentimento expresso pelo autor.

Trata-se de um problema de classificação binária supervisionada. O modelo aprende a partir de um conjunto de avaliações já rotuladas como positivas ou negativas e, depois de treinado, consegue classificar textos que nunca viu antes.

Objetivos
- Construir uma base de dados de avaliações de filmes rotuladas por sentimento
- Aplicar técnicas de pré-processamento textual (limpeza, tokenização, remoção de stopwords)
- Representar o texto em formato numérico através de vetorização
- Treinar e comparar diferentes algoritmos de classificação
- Avaliar o desempenho dos modelos com métricas apropriadas
- Identificar qual abordagem oferece o melhor resultado para o problema

# Base de dados

Fonte: https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews

Atributos:

review: Texto da avaliação escrita pelo usuário.

sentimento:	Rótulo da classe: positivo ou negativo

## Fluxo de dados v2

O fluxo ativo utiliza 5 mil avaliações, selecionadas de forma estratificada e
reproduzível a partir do arquivo original `data/raw/IMDB_Dataset.csv`. Os textos
seguem diretamente para a geração de embeddings; não há etapa de normalização.

Execute os passos abaixo a partir da raiz do repositório:

```bash
python -m src.data.prepare_dataset
python -m src.preprocessing.encoding_v2
python -m src.preprocessing.embedding_v2
```

Os arquivos gerados ficam em `data/processed/`, que é ignorado pelo Git.
Os quatro modelos ativos (`logistic_regression_v2`, `knn_v2`,
`decision_tree_v2` e `mlp_v2`) consomem `IMDB_5k_embeddings_v2.csv`.

O extrator de características padrão é
[`distilbert/distilbert-base-uncased-finetuned-sst-2-english`](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english),
um checkpoint DistilBERT ajustado para análise de sentimento em inglês e
distribuído sob licença Apache 2.0. O fluxo usa suas representações de texto
como embeddings e preserva os rótulos IMDb como alvo dos classificadores.


### Regressão Logística v3 (algoritmo genético e SHAP)

A v3 complementa a v2 sem substituí-la. O notebook `notebooks/04_regressao_logistica_v3.ipynb` compara GridSearchCV com um algoritmo genético para selecionar `C` e `class_weight`, usando F1 macro em validação cruzada estratificada no treino. Depois escolhe a configuração pelos resultados de CV, treina com treino + validação e avalia uma vez no teste. O SHAP LinearExplainer explica as dimensões dos embeddings; elas são coordenadas latentes, não termos textuais.

Execute após gerar os embeddings v2, a partir da raiz do projeto ou abrindo o notebook em `notebooks/`. Dependências: `pip install -r requirements.txt`.

## Estrutura do repositório

```text
.
├── .github/
│   ├── ISSUE_TEMPLATE/
│   │   └── task.md
│   └── pull_request_template.md
├── data/
│   ├── raw/
│   │   └── .gitkeep
│   ├── processed/
│   │   └── .gitkeep
│   └── README.md
├── notebooks/
│   └── .gitkeep
├── src/
│   ├── data/
│   │   └── __init__.py
│   ├── preprocessing/
│   │   └── __init__.py
│   ├── models/
│   │   └── __init__.py
│   ├── evaluation/
│   │   └── __init__.py
│   ├── utils/
│   │   └── __init__.py
│   └── __init__.py
├── tests/
│   ├── .gitkeep
│   └── __init__.py
├── results/
│   ├── figures/
│   │   └── .gitkeep
│   └── metrics/
│       └── .gitkeep
├── .gitignore
├── README.md
└── requirements.txt
```

### Finalidade dos diretórios

- `data/raw/`: datasets originais, sem alterações. Os arquivos de dados não devem ser versionados por padrão.
- `data/processed/`: dados gerados por limpeza, transformação ou preparação. Esses arquivos também não devem ser versionados por padrão.
- `notebooks/`: análises exploratórias, experimentos e registros de investigação em Jupyter.
- `src/data/`: código reutilizável de carregamento e manipulação inicial dos dados.
- `src/preprocessing/`: código reutilizável de pré-processamento.
- `src/models/`: código de modelos e treinamento a ser desenvolvido pelos alunos.
- `src/evaluation/`: código de avaliação e métricas a ser desenvolvido pelos alunos.
- `src/utils/`: funções auxiliares compartilhadas pelo projeto.
- `tests/`: testes automatizados do código produzido pela equipe.
- `results/figures/`: figuras e gráficos gerados pelos experimentos.
- `results/metrics/`: resultados de métricas gerados pelos experimentos.
- `.github/`: modelos para Issues e Pull Requests.

Os notebooks devem apoiar a exploração e a comunicação dos experimentos. Coloque código reutilizável em `src/` para evitar concentrar toda a implementação nos notebooks.

## Configuração do ambiente

É recomendado utilizar Python 3.10 ou uma versão mais recente compatível com as dependências do projeto.

1. Clone o repositório e acesse sua pasta:

   ```bash
   git clone <URL_DO_REPOSITORIO>
   cd <NOME_DO_REPOSITORIO>
   ```

2. Crie um ambiente virtual:

   ```bash
   python -m venv .venv
   ```

3. Ative o ambiente virtual:

   No Linux ou macOS:

   ```bash
   source .venv/bin/activate
   ```

   No Windows (PowerShell):

   ```powershell
   .venv\Scripts\Activate.ps1
   ```

4. Instale as dependências:

   ```bash
   pip install -r requirements.txt
   ```

## Organização dos dados

Armazene os datasets originais em `data/raw/` e preserve-os sem modificações. Salve em `data/processed/` apenas os dados resultantes de limpeza, transformação ou preparação.

Datasets e artefatos gerados podem ser grandes ou conter informações que não devem ser publicadas. Por isso, o `.gitignore` impede o versionamento desses arquivos por padrão. Os arquivos `.gitkeep` mantêm a estrutura das pastas no Git. Se a equipe precisar compartilhar dados, deve combinar um meio apropriado e documentar como obtê-los em `data/README.md`.

## Fluxo de desenvolvimento

O fluxo esperado é:

```text
Issue → Branch → Commits → Pull Request → Code Review → Approval → Merge
```

Regras do projeto:

1. Toda alteração de código deve estar associada a uma Issue.
2. Cada atividade deve ser desenvolvida em uma branch própria.
3. Não devem ser realizados commits diretamente na `main`.
4. Toda alteração deve entrar na `main` por meio de Pull Request.
5. O Pull Request deve estar associado à Issue correspondente. Quando o merge concluir a atividade, use `Closes #numero_da_issue` na descrição do PR.
6. O autor do Pull Request não pode aprovar o próprio PR.
7. Todo PR precisa de pelo menos uma aprovação de outro integrante da equipe antes do merge.
8. Cada integrante deve utilizar sua própria conta GitHub e realizar seus próprios commits.
9. O histórico do GitHub será utilizado para acompanhar a participação individual dos integrantes.

### Exemplo de início de uma atividade

Depois de criar ou escolher uma Issue, atualize a `main` local e crie uma branch com um nome descritivo:

```bash
git switch main
git pull
git switch -c issue-12-descricao-curta
```

Faça commits pequenos e claros. Ao concluir a atividade, envie a branch e abra um Pull Request utilizando o modelo do repositório.

## Observação

Este template não contém uma solução de Machine Learning. A escolha das técnicas, a implementação, os testes, os experimentos e a análise dos resultados são responsabilidades dos alunos.
