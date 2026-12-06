# Dados do projeto

Este diretório organiza os dados utilizados no projeto.

- `raw/`: armazene aqui os datasets originais, sem alterações.
- `processed/`: armazene aqui a amostra estratificada de 5 mil avaliações,
  os rótulos codificados e os embeddings produzidos pelo fluxo v2.

Com o arquivo IMDb de 50 mil avaliações em `raw/IMDB_Dataset.csv`, gere os
artefatos do fluxo ativo a partir da raiz do projeto:

```bash
python -m src.data.prepare_dataset
python -m src.preprocessing.encoding_v2
python -m src.preprocessing.embedding_v2
```

A amostra é selecionada com semente fixa, preserva a proporção das classes e
mantém os textos originais. Não é necessário gerar um arquivo normalizado.

Os arquivos de dados são ignorados pelo Git por padrão. Apenas os arquivos `.gitkeep` são versionados para preservar a estrutura dos diretórios.

Se os dados precisarem ser obtidos de uma fonte externa, documente nesta página a origem, os termos de uso e as instruções de obtenção, sem adicionar ao repositório arquivos grandes, sensíveis ou cuja redistribuição não seja permitida.
