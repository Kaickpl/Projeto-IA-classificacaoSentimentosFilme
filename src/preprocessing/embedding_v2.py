"""Generate embeddings for the v2 IMDb pipeline.

The pipeline embeds 5,000 raw IMDb reviews with a sentiment-tuned DistilBERT
checkpoint. Inputs are truncated to 256 tokens; encoding runs in batches of 32.
"""
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "IMDB_Dataset_5k_encoded_v2.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "IMDB_5k_embeddings_v2.npy"
)

CSV_OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "IMDB_5k_embeddings_v2.csv"
)

MODEL_NAME = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
EMBEDDING_DIM = 768
BATCH_SIZE = 32
MAX_SEQ_LENGTH = 256


def load_model(model_name: str = MODEL_NAME):
    from sentence_transformers import SentenceTransformer

    # SentenceTransformer adds mean pooling when the Hub model has no
    # Sentence Transformers modules. The checkpoint was fine-tuned for
    # English sentiment and is licensed under Apache 2.0.
    model = SentenceTransformer(model_name)
    model.max_seq_length = MAX_SEQ_LENGTH
    return model


def check_reviews(df: pd.DataFrame) -> None:
    if "review" not in df.columns:
        raise ValueError("A coluna 'review' não foi encontrada no dataset.")

    missing = df["review"].isnull().sum()
    empty = (df["review"].astype(str).str.strip() == "").sum()

    if missing or empty:
        raise ValueError(
            f"A coluna 'review' possui {missing} valores ausentes e {empty} valores vazios."
        )


def generate_embeddings(
    texts: list[str],
    model=None,
    batch_size: int = BATCH_SIZE,
) -> np.ndarray:
    if model is None:
        model = load_model()

    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
    )

    return np.asarray(embeddings, dtype=np.float32)


def validate_embeddings(embeddings: np.ndarray, n_reviews: int) -> None:
    expected_shape = (n_reviews, EMBEDDING_DIM)

    if embeddings.shape != expected_shape:
        raise ValueError(
            f"Formato inesperado: {embeddings.shape}, esperado {expected_shape}."
        )

    if not np.isfinite(embeddings).all():
        raise ValueError("Os embeddings possuem valores inválidos (NaN ou infinito).")


def embeddings_to_dataframe(
    embeddings: np.ndarray,
    sentiments=None,
) -> pd.DataFrame:
    df_embeddings = pd.DataFrame(
        embeddings,
        columns=[f"emb_{i}" for i in range(embeddings.shape[1])],
    )

    if sentiments is not None:
        df_embeddings["sentiment"] = np.asarray(sentiments)

    return df_embeddings


def embed_dataset(
    input_file: Path,
    output_file: Path,
    model=None,
    csv_output_file: Path | None = None,
) -> np.ndarray:
    df = pd.read_csv(input_file)
    check_reviews(df)

    embeddings = generate_embeddings(df["review"].tolist(), model=model)
    validate_embeddings(embeddings, len(df))

    output_file.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_file, embeddings)

    if csv_output_file is not None:
        sentiments = df["sentiment"] if "sentiment" in df.columns else None
        embeddings_to_dataframe(embeddings, sentiments).to_csv(
            csv_output_file,
            index=False,
        )

    return embeddings


if __name__ == "__main__":
    if INPUT_FILE.exists():
        embeddings = embed_dataset(
            INPUT_FILE,
            OUTPUT_FILE,
            csv_output_file=CSV_OUTPUT_FILE,
        )

        print("Embeddings v2 concluídos.")
        print(f"Arquivo NPY salvo em: {OUTPUT_FILE}")
        print(f"Tabela CSV salva em: {CSV_OUTPUT_FILE}")
        print(f"Formato da matriz: {embeddings.shape}")
    else:
        print(f"Arquivo de entrada não encontrado: {INPUT_FILE}")
