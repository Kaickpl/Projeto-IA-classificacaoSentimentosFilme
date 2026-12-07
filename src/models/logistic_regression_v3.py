"""Regressão logística v3: GridSearchCV, algoritmo genético e SHAP."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from preprocessing.embedding_v2 import INPUT_FILE as TEXT_INPUT_FILE, load_model as load_embedding_model

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
from data.split import split_data  # noqa: E402

INPUT_FILE = PROJECT_ROOT / "data" / "processed" / "IMDB_5k_embeddings_v2.csv"
SEED = 42
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
GRID = {"C": np.logspace(-3, 3, 13), "solver": ["lbfgs"], "class_weight": [None, "balanced"]}


def genetic_search(X, y, generations=8, population_size=12, seed=SEED):
    """AG elitista com crossover e mutação; fitness é F1 macro em CV estratificada."""
    rng = np.random.default_rng(seed)
    cache = {}

    def fitness(individual):
        key = (round(float(individual[0]), 6), individual[1])
        if key not in cache:
            model = LogisticRegression(C=10 ** key[0], class_weight=key[1], max_iter=2000, random_state=SEED)
            cache[key] = cross_val_score(model, X, y, scoring="f1_macro", cv=CV, n_jobs=-1).mean()
        return cache[key]

    population = [(float(rng.uniform(-3, 3)), rng.choice([None, "balanced"])) for _ in range(population_size)]
    history = []
    for _ in range(generations):
        ranked = sorted(population, key=fitness, reverse=True)
        next_gen = ranked[:2]
        while len(next_gen) < population_size:
            p1, p2 = ranked[int(rng.integers(min(4, len(ranked))))], ranked[int(rng.integers(min(4, len(ranked))))]
            child = (p1[0] if rng.random() < .5 else p2[0], p1[1] if rng.random() < .5 else p2[1])
            if rng.random() < .3:
                child = (float(np.clip(child[0] + rng.normal(0, .6), -3, 3)), child[1])
            if rng.random() < .2:
                child = (child[0], "balanced" if child[1] is None else None)
            next_gen.append(child)
        population = next_gen
        best_generation = max(population, key=fitness)
        history.append({"generation": len(history) + 1, "best_f1_macro": float(fitness(best_generation))})
    best = max(population, key=fitness)
    return {"C": 10 ** best[0], "class_weight": best[1]}, float(fitness(best)), cache, history


def run(input_file=INPUT_FILE, generations=8, population_size=12, shap_samples=100):
    df = pd.read_csv(input_file)
    cols = [c for c in df if c.startswith("emb_")]
    X, y = df[cols], df["sentiment"]
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)
    grid = GridSearchCV(LogisticRegression(max_iter=2000, random_state=SEED), GRID, scoring="f1_macro", cv=CV, n_jobs=-1).fit(X_train, y_train)
    ag_params, ag_score, evaluations, history = genetic_search(X_train, y_train, generations, population_size)
    winner = ag_params if ag_score > grid.best_score_ else grid.best_params_
    X_final, y_final = pd.concat([X_train, X_val]), pd.concat([y_train, y_val])
    model = LogisticRegression(max_iter=2000, random_state=SEED, **winner).fit(X_final, y_final)
    y_pred = model.predict(X_test)
    rng = np.random.default_rng(SEED)
    indices = rng.choice(len(X_test), min(shap_samples, len(X_test)), replace=False)
    explainer = shap.LinearExplainer(model, X_final)
    values = np.asarray(explainer(X_test.iloc[indices]).values)
    importance = pd.DataFrame({"feature": cols, "mean_abs_shap": np.abs(values).mean(axis=0)}).sort_values("mean_abs_shap", ascending=False)
    if len(df) != len(pd.read_csv(TEXT_INPUT_FILE, usecols=["review"])):
        raise ValueError("A quantidade de textos não corresponde às linhas dos embeddings.")
    raw_texts = pd.read_csv(TEXT_INPUT_FILE, usecols=["review"])["review"]
    review_texts = raw_texts.iloc[X_test.index[indices]].astype(str).tolist()
    return {"grid_params": grid.best_params_, "grid_cv_f1_macro": grid.best_score_, "ag_params": ag_params, "ag_cv_f1_macro": ag_score, "winner": winner, "test_report": classification_report(y_test, y_pred, output_dict=True), "shap_values": values, "shap_importance": importance, "history": history, "evaluations": evaluations, "feature_names": cols, "explained_X": X_test.iloc[indices], "review_texts": review_texts, "final_model": model}


def explain_review_texts(result, n_reviews=3, max_evals=100):
    """Explain selected test reviews in text space; expensive, so kept separate."""
    texts = result["review_texts"][:n_reviews]
    encoder = load_embedding_model()
    masker = shap.maskers.Text(encoder.tokenizer)

    def predict_positive(text_batch):
        embeddings = encoder.encode(list(text_batch), convert_to_numpy=True, show_progress_bar=False)
        return result["final_model"].predict_proba(embeddings)[:, 1]

    explainer = shap.Explainer(predict_positive, masker, algorithm="partition")
    return [explainer([text], max_evals=max_evals) for text in texts]


if __name__ == "__main__":
    result = run()
    print("Grid:", result["grid_params"], result["grid_cv_f1_macro"])
    print("AG:", result["ag_params"], result["ag_cv_f1_macro"])
    print("Escolhido:", result["winner"])
    print(pd.DataFrame(result["test_report"]).T)
    print(result["shap_importance"].head(10))
