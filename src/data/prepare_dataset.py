"""Create the reproducible 5,000-review sample used by the v2 pipeline."""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_FILE = PROJECT_ROOT / "data" / "raw" / "IMDB_Dataset.csv"
OUTPUT_FILE = PROJECT_ROOT / "data" / "processed" / "IMDB_Dataset_5k.csv"
SAMPLE_SIZE = 5_000
RANDOM_STATE = 42


def prepare_dataset(
    input_file: Path = INPUT_FILE,
    output_file: Path = OUTPUT_FILE,
    sample_size: int = SAMPLE_SIZE,
) -> pd.DataFrame:
    """Save a deterministic, stratified sample while preserving raw reviews."""
    df = pd.read_csv(input_file)

    required_columns = {"review", "sentiment"}
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(f"Colunas obrigatórias ausentes: {sorted(missing_columns)}")

    if sample_size <= 0 or sample_size > len(df):
        raise ValueError(
            f"A amostra precisa estar entre 1 e {len(df)} linhas; recebido {sample_size}."
        )

    sample, _ = train_test_split(
        df,
        train_size=sample_size,
        random_state=RANDOM_STATE,
        stratify=df["sentiment"],
    )
    sample = sample.reset_index(drop=True)

    output_file.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(output_file, index=False)
    return sample


if __name__ == "__main__":
    sample = prepare_dataset()
    print(f"Amostra salva em: {OUTPUT_FILE}")
    print(f"Formato: {sample.shape}")
    print("Distribuição dos sentimentos:")
    print(sample["sentiment"].value_counts().sort_index())
