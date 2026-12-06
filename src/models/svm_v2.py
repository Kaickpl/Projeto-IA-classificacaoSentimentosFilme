import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data.split import split_data  # noqa: E402

INPUT_FILE = PROJECT_ROOT / "data" / "processed" / "IMDB_5k_embeddings_v2.csv"
COLUNA_ROTULO = "sentiment"
RANDOM_STATE = 42

# O gamma só é usado pelo kernel RBF; por isso cada kernel tem a sua grade.
GRADE = [
    {
        "kernel": ["linear"],
        "C": [0.001, 0.01, 0.1, 1],
    },
    {
        "kernel": ["rbf"],
        "C": [0.1, 1, 10, 100],
        "gamma": ["scale", 0.0001, 0.001],
    },
]


def carregar_dados(caminho):
    df = pd.read_csv(caminho)

    if COLUNA_ROTULO not in df.columns:
        raise KeyError(f"O arquivo CSV precisa conter a coluna '{COLUNA_ROTULO}'.")

    y = df[COLUNA_ROTULO].values
    X = df.drop(columns=[COLUNA_ROTULO]).values.astype(float)
    return X, y


def treinar(X_train, y_train, kernel="rbf", C=1.0, gamma="scale"):
    """Treina um SVM precedido de padronização das características.

    O SVM é sensível à escala das variáveis, então o StandardScaler fica no
    mesmo pipeline: a média e o desvio são calculados apenas com os dados de
    treinamento e reaplicados na validação e no teste.
    """
    modelo = make_pipeline(
        StandardScaler(),
        SVC(kernel=kernel, C=C, gamma=gamma, random_state=RANDOM_STATE),
    )
    modelo.fit(X_train, y_train)
    return modelo


def buscar_hiperparametros(X_train, y_train, X_val, y_val):
    resultados = []
    melhores_params, melhor_f1 = None, -1.0

    for params in ParameterGrid(GRADE):
        modelo = treinar(X_train, y_train, **params)
        f1_val = f1_score(y_val, modelo.predict(X_val), average="macro")

        resultados.append({
            "param_kernel": params["kernel"],
            "param_C": params["C"],
            "param_gamma": params.get("gamma", "-"),
            "val_f1_macro": f1_val,
        })

        if f1_val > melhor_f1:
            melhores_params, melhor_f1 = params, f1_val

    resultados = (
        pd.DataFrame(resultados)
        .sort_values("val_f1_macro", ascending=False, kind="stable")
        .reset_index(drop=True)
    )
    return melhores_params, resultados


if __name__ == "__main__":
    if not INPUT_FILE.exists():
        print(f"Erro: Arquivo não encontrado em: {INPUT_FILE}")
        print("Gere os embeddings v2 (src/preprocessing/embedding_v2.py) antes de rodar este arquivo.")
        sys.exit(1)

    X, y = carregar_dados(INPUT_FILE)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)

    print("Buscando hiperparâmetros para SVM (v2)...")
    melhores_params, resultados = buscar_hiperparametros(X_train, y_train, X_val, y_val)
    print("Melhores parâmetros encontrados:", melhores_params)
    print(f"F1 macro na validação: {resultados['val_f1_macro'].iloc[0]:.4f}")

    # Treinamento final unindo Treino + Validação
    X_train_final = np.vstack((X_train, X_val))
    y_train_final = np.hstack((y_train, y_val))
    modelo = treinar(X_train_final, y_train_final, **melhores_params)

    print("\n=== RELATÓRIO DE CLASSIFICAÇÃO SVM (TESTE V2) ===")
    print(classification_report(y_test, modelo.predict(X_test)))

    models_dir = PROJECT_ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(modelo, models_dir / "svm_v2.joblib")
    print(f"Modelo salvo em: {models_dir / 'svm_v2.joblib'}")
