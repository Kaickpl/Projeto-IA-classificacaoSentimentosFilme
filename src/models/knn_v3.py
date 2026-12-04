import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # salva as figuras em arquivo, sem abrir janelas
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    classification_report,
    f1_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data.split import split_data  # noqa: E402

# ---------------------------------------------------------------- Caminhos
INPUT_FILE = PROJECT_ROOT / "data" / "processed" / "IMDB_menor_embeddings_v2.csv"
METRICS = PROJECT_ROOT / "results" / "metrics" / "knn"
FIGURES = PROJECT_ROOT / "results" / "figures" / "knn"
MODELO_PATH = PROJECT_ROOT / "src" / "models" / "knn_v3.joblib"

SALVAR_MODELO = False  # no notebook o joblib.dump estava comentado

# ---------------------------------------------------------------- Configurações
COLUNA_ROTULO = "sentiment"

GRADE = {
    "n_neighbors": [3, 5, 7, 9, 11, 15, 21, 31, 41, 51, 71, 101],
    "weights": ["uniform", "distance"],
    "metric": ["euclidean", "cosine"],
}

# Espaço de busca do PSO (mais amplo que a grade)
OPCOES_WEIGHTS = ["uniform", "distance"]
OPCOES_METRIC = ["euclidean", "cosine", "manhattan"]
LIMITES_K = (1, 150)

LIMITE_INF = np.array([LIMITES_K[0], 0.0, 0.0])
LIMITE_SUP = np.array([LIMITES_K[1], len(OPCOES_WEIGHTS) - 1e-9, len(OPCOES_METRIC) - 1e-9])

N_PARTICULAS = 20
N_ITERACOES = 20

# SHAP
N_FUNDO = 20       # resumo do treino (k-means) usado como referência
N_EXPLICAR = 100   # amostras do teste que serão explicadas
N_SAMPLES = 1000   # avaliações por amostra (mais = mais preciso e mais lento)
SEED = 42

# Mesmos folds para Grid e PSO (equivale ao cv=5 da v2)
CV = StratifiedKFold(n_splits=5)


# ---------------------------------------------------------------- Funções
def carregar_dados(caminho):
    df = pd.read_csv(caminho)
    y = df[COLUNA_ROTULO].values
    X = df.drop(columns=[COLUNA_ROTULO]).values.astype(float)
    nomes = df.drop(columns=[COLUNA_ROTULO]).columns.tolist()
    return X, y, nomes


def decodificar(pos):
    """Converte a posição contínua da partícula em hiperparâmetros do KNN."""
    return {
        "n_neighbors": int(np.clip(round(pos[0]), LIMITES_K[0], LIMITES_K[1])),
        "weights": OPCOES_WEIGHTS[int(np.clip(np.floor(pos[1]), 0, len(OPCOES_WEIGHTS) - 1))],
        "metric": OPCOES_METRIC[int(np.clip(np.floor(pos[2]), 0, len(OPCOES_METRIC) - 1))],
    }


def codificar(params):
    """Inverso de decodificar: hiperparâmetros -> posição (no meio do intervalo categórico)."""
    return np.array([
        params["n_neighbors"],
        OPCOES_WEIGHTS.index(params["weights"]) + 0.5,
        OPCOES_METRIC.index(params["metric"]) + 0.5,
    ], dtype=float)


def fitness(params, X_train, y_train, cache):
    """F1 macro médio na validação cruzada, com cache para não reavaliar combinações."""
    chave = (params["n_neighbors"], params["weights"], params["metric"])
    if chave not in cache:
        cache[chave] = cross_val_score(
            KNeighborsClassifier(**params),
            X_train, y_train,
            cv=CV, scoring="f1_macro", n_jobs=-1,
        ).mean()
    return cache[chave]


def pso(X_train, y_train, cache, n_particulas=20, n_iteracoes=20, inercia=0.7,
        c1=1.5, c2=1.5, semente_inicial=None, seed=42):
    rng = np.random.default_rng(seed)
    amplitude = LIMITE_SUP - LIMITE_INF

    pos = rng.uniform(LIMITE_INF, LIMITE_SUP, size=(n_particulas, 3))
    if semente_inicial is not None:
        pos[0] = codificar(semente_inicial)
    vel = rng.uniform(-0.1 * amplitude, 0.1 * amplitude, size=pos.shape)

    pbest = pos.copy()
    pbest_score = np.array([fitness(decodificar(p), X_train, y_train, cache) for p in pos])
    g = pbest_score.argmax()
    gbest, gbest_score = pbest[g].copy(), pbest_score[g]

    historico = []
    for it in range(1, n_iteracoes + 1):
        r1, r2 = rng.random(pos.shape), rng.random(pos.shape)
        vel = inercia * vel + c1 * r1 * (pbest - pos) + c2 * r2 * (gbest - pos)
        vel = np.clip(vel, -0.2 * amplitude, 0.2 * amplitude)
        pos = np.clip(pos + vel, LIMITE_INF, LIMITE_SUP)

        for i, p in enumerate(pos):
            s = fitness(decodificar(p), X_train, y_train, cache)
            if s > pbest_score[i]:
                pbest[i], pbest_score[i] = p.copy(), s

        g = pbest_score.argmax()
        if pbest_score[g] > gbest_score:
            gbest, gbest_score = pbest[g].copy(), pbest_score[g]

        historico.append({
            "iteracao": it,
            "melhor_cv_f1_macro": gbest_score,
            "melhores_params": str(decodificar(gbest)),
            "avaliacoes_unicas": len(cache),
        })

    return decodificar(gbest), float(gbest_score), pd.DataFrame(historico)


def main():
    if not INPUT_FILE.exists():
        print(f"Erro: Arquivo não encontrado em: {INPUT_FILE}")
        sys.exit(1)

    # 1-2. Carregamento e separação X / y
    X, y, nomes_features = carregar_dados(INPUT_FILE)
    print(X.shape, y.shape)
    print(np.unique(y, return_counts=True))

    # 3. Divisão treino / validação / teste
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)
    print("Treinamento:", X_train.shape)
    print("Validação:", X_val.shape)
    print("Teste:", X_test.shape)

    # 4. GridSearchCV (linha de base)
    t0 = time.time()
    busca = GridSearchCV(
        KNeighborsClassifier(),
        param_grid=GRADE,
        cv=CV,
        scoring="f1_macro",
        n_jobs=-1,
    )
    busca.fit(X_train, y_train)
    tempo_grid = time.time() - t0

    print("\nMelhores parâmetros (Grid):", busca.best_params_)
    print(f"F1 macro médio na validação cruzada (Grid): {busca.best_score_:.4f}")
    print(f"Tempo do Grid: {tempo_grid:.1f}s")

    # 5. PSO (reaproveita as avaliações do Grid e começa no melhor ponto dele)
    cache = {
        (int(p["n_neighbors"]), p["weights"], p["metric"]): float(s)
        for p, s in zip(busca.cv_results_["params"], busca.cv_results_["mean_test_score"])
    }
    n_avaliacoes_grid = len(cache)

    t0 = time.time()
    pso_params, pso_score, historico_pso = pso(
        X_train, y_train, cache,
        n_particulas=N_PARTICULAS,
        n_iteracoes=N_ITERACOES,
        semente_inicial=busca.best_params_,
        seed=SEED,
    )
    tempo_pso = time.time() - t0

    print("\nMelhores parâmetros (PSO):", pso_params)
    print(f"F1 macro médio na validação cruzada (PSO): {pso_score:.4f}")
    print(f"Combinações novas avaliadas pelo PSO: {len(cache) - n_avaliacoes_grid}")
    print(f"Tempo do PSO: {tempo_pso:.1f}s")

    # 6. Escolha dos melhores hiperparâmetros (só pelo CV; em empate, fica o Grid)
    if pso_score > busca.best_score_:
        metodo_vencedor = "PSO"
        melhores_params = pso_params
        melhor_cv_f1 = pso_score
    else:
        metodo_vencedor = "Grid"
        melhores_params = dict(busca.best_params_)
        melhor_cv_f1 = float(busca.best_score_)

    print(f"\nGrid: {busca.best_params_} -> {busca.best_score_:.4f}")
    print(f"PSO : {pso_params} -> {pso_score:.4f}")
    print(f"Vencedor: {metodo_vencedor}")
    print("Parâmetros escolhidos:", melhores_params)

    # 7. Treino final (treino + validação) e avaliação no teste
    X_train_final = np.vstack([X_train, X_val])
    y_train_final = np.hstack([y_train, y_val])

    modelo_final = KNeighborsClassifier(**melhores_params)
    modelo_final.fit(X_train_final, y_train_final)
    y_pred = modelo_final.predict(X_test)

    # Linha de base: melhor do Grid, mesmo procedimento de treino final
    modelo_grid = KNeighborsClassifier(**busca.best_params_).fit(X_train_final, y_train_final)
    f1_teste_grid = f1_score(y_test, modelo_grid.predict(X_test), average="macro")

    print("\n=== RELATÓRIO DE CLASSIFICAÇÃO KNN (TESTE V3) ===")
    print(classification_report(y_test, y_pred))

    # 8. SHAP
    rng = np.random.default_rng(SEED)
    idx_explicar = rng.choice(len(X_test), size=min(N_EXPLICAR, len(X_test)), replace=False)
    X_explicar = X_test[idx_explicar]

    idx_pos = list(modelo_final.classes_).index(1)  # índice da classe positiva

    fundo = shap.kmeans(X_train_final, N_FUNDO)
    explicador = shap.KernelExplainer(modelo_final.predict_proba, fundo)

    print("Calculando SHAP (pode demorar)...")
    t0 = time.time()
    valores = explicador.shap_values(X_explicar, nsamples=N_SAMPLES)
    tempo_shap = time.time() - t0

    # Compatibilidade entre versões do shap (lista por classe ou array 3D)
    if isinstance(valores, list):
        shap_pos = np.asarray(valores[idx_pos])
    elif valores.ndim == 3:
        shap_pos = valores[:, :, idx_pos]
    else:
        shap_pos = valores

    valor_base = np.atleast_1d(explicador.expected_value)[idx_pos]
    print(f"SHAP calculado em {tempo_shap:.1f}s | formato: {shap_pos.shape}")

    # Verificação da propriedade aditiva: base + soma(SHAP) = probabilidade prevista
    prob_prevista = modelo_final.predict_proba(X_explicar)[:, idx_pos]
    prob_reconstruida = valor_base + shap_pos.sum(axis=1)
    print("Maior diferença (previsto vs reconstruído):", np.abs(prob_prevista - prob_reconstruida).max())

    importancia = pd.DataFrame({
        "feature": nomes_features,
        "shap_medio_abs": np.abs(shap_pos).mean(axis=0),
    }).sort_values("shap_medio_abs", ascending=False).reset_index(drop=True)

    print("\nTop 10 dimensões do embedding por importância SHAP:")
    print(importancia.head(10).to_string())

    # 9a. Salvamento do modelo (opcional)
    if SALVAR_MODELO:
        MODELO_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(modelo_final, MODELO_PATH)
        print(f"Modelo salvo em: {MODELO_PATH}")

    # 9b. Salvamento das métricas
    METRICS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)

    rel = classification_report(y_test, y_pred, output_dict=True)
    pd.DataFrame(rel).transpose().to_csv(METRICS / "knn_v3_classification_report.csv")

    resumo = {
        "best_params": melhores_params,
        "cv_f1_macro": melhor_cv_f1,
        "test_f1_macro": rel["macro avg"]["f1-score"],
        "test_accuracy": rel["accuracy"],
        "metodo_vencedor": metodo_vencedor,
        "grid_best_params": busca.best_params_,
        "grid_cv_f1_macro": busca.best_score_,
        "grid_test_f1_macro": f1_teste_grid,
        "pso_best_params": pso_params,
        "pso_cv_f1_macro": pso_score,
        "pso_combinacoes_novas": len(cache) - n_avaliacoes_grid,
        "tempo_grid_s": round(tempo_grid, 1),
        "tempo_pso_s": round(tempo_pso, 1),
    }
    with open(METRICS / "knn_v3_resumo.json", "w") as f:
        json.dump(resumo, f, indent=2, default=str)

    pd.DataFrame(busca.cv_results_).to_csv(METRICS / "knn_v3_gridsearch.csv", index=False)

    historico_pso.to_csv(METRICS / "knn_v3_pso_historico.csv", index=False)

    avaliacoes = pd.DataFrame(
        [{"n_neighbors": k, "weights": w, "metric": m, "cv_f1_macro": s}
         for (k, w, m), s in cache.items()]
    ).sort_values("cv_f1_macro", ascending=False, kind="stable")
    avaliacoes.to_csv(METRICS / "knn_v3_pso_avaliacoes.csv", index=False)

    importancia.to_csv(METRICS / "knn_v3_shap_importancia.csv", index=False)

    # 9c. Salvamento das figuras
    disp = ConfusionMatrixDisplay.from_predictions(y_test, y_pred, cmap="Blues")
    disp.ax_.set_title("Matriz de confusão - KNN")
    plt.savefig(FIGURES / "knn_v3_matriz_confusao.png", dpi=300, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(7, 4))
    plt.plot(historico_pso["iteracao"], historico_pso["melhor_cv_f1_macro"], marker="o")
    plt.axhline(busca.best_score_, color="gray", linestyle="--", label="Melhor do Grid")
    plt.xlabel("Iteração")
    plt.ylabel("F1 macro médio (CV)")
    plt.title("Convergência do PSO")
    plt.legend()
    plt.savefig(FIGURES / "knn_v3_pso_convergencia.png", dpi=300, bbox_inches="tight")
    plt.close()

    shap.summary_plot(shap_pos, X_explicar, feature_names=nomes_features, max_display=20, show=False)
    plt.title("SHAP - impacto das dimensões na probabilidade de sentimento positivo")
    plt.savefig(FIGURES / "knn_v3_shap_resumo.png", dpi=300, bbox_inches="tight")
    plt.close()

    shap.summary_plot(shap_pos, X_explicar, feature_names=nomes_features,
                      plot_type="bar", max_display=20, show=False)
    plt.title("SHAP - importância média (|SHAP|)")
    plt.savefig(FIGURES / "knn_v3_shap_barras.png", dpi=300, bbox_inches="tight")
    plt.close()

    print(f"\nMétricas salvas em: {METRICS}")
    print(f"Figuras salvas em: {FIGURES}")


if __name__ == "__main__":
    main()
