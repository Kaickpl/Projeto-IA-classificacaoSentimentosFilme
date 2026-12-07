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
from sklearn.tree import DecisionTreeClassifier, plot_tree  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data.split import split_data  # noqa: E402

# ---------------------------------------------------------------- Caminhos
INPUT_FILE = PROJECT_ROOT / "data" / "processed" / "IMDB_5k_embeddings_v2.csv"
METRICS = PROJECT_ROOT / "results" / "metrics" / "decision_tree"
FIGURES = PROJECT_ROOT / "results" / "figures" / "decision_tree"
MODELO_PATH = PROJECT_ROOT / "src" / "models" / "decision_tree_v3.joblib"

SALVAR_MODELO = False

# ---------------------------------------------------------------- Configurações
COLUNA_ROTULO = "sentiment"

# Grade base para o GridSearchCV
GRADE = {
    "criterion": ["gini", "entropy"],
    "max_depth": [3, 5, 10, 15, None],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 5],
}

# Espaço de busca do Algoritmo Genético (AG)
OPCOES_CRITERION = ["gini", "entropy", "log_loss"]
LIMITES_MAX_DEPTH = (2, 35)          # 35 representa None (sem limite)
LIMITES_MIN_SPLIT = (2, 30)
LIMITES_MIN_LEAF = (1, 20)
LIMITES_CCP_ALPHA = (0.0, 0.02)

# Hiperparâmetros do AG
TAM_POPULACAO = 20
N_GERACOES = 20
TAXA_CRUZAMENTO = 0.8
TAXA_MUTACAO = 0.25
TAM_TORNEIO = 3
SEED = 42

CV = StratifiedKFold(n_splits=5)


# ---------------------------------------------------------------- Funções Auxiliares
def carregar_dados(caminho):
    df = pd.read_csv(caminho)
    y = df[COLUNA_ROTULO].values
    X = df.drop(columns=[COLUNA_ROTULO]).values.astype(float)
    nomes = df.drop(columns=[COLUNA_ROTULO]).columns.tolist()
    return X, y, nomes


def decodificar(gene):
    """Converte o cromossomo contínuo em dicionário de hiperparâmetros da DecisionTree."""
    depth_val = int(np.clip(round(gene[1]), LIMITES_MAX_DEPTH[0], LIMITES_MAX_DEPTH[1]))
    max_depth = None if depth_val >= LIMITES_MAX_DEPTH[1] else depth_val

    return {
        "criterion": OPCOES_CRITERION[int(np.clip(np.floor(gene[0]), 0, len(OPCOES_CRITERION) - 1))],
        "max_depth": max_depth,
        "min_samples_split": int(np.clip(round(gene[2]), LIMITES_MIN_SPLIT[0], LIMITES_MIN_SPLIT[1])),
        "min_samples_leaf": int(np.clip(round(gene[3]), LIMITES_MIN_LEAF[0], LIMITES_MIN_LEAF[1])),
        "ccp_alpha": round(float(np.clip(gene[4], LIMITES_CCP_ALPHA[0], LIMITES_CCP_ALPHA[1])), 5),
        "random_state": SEED,
    }


def codificar(params):
    """Inverso de decodificar: hiperparâmetros -> cromossomo."""
    depth_val = LIMITES_MAX_DEPTH[1] if params.get("max_depth") is None else params["max_depth"]
    return np.array([
        OPCOES_CRITERION.index(params.get("criterion", "gini")) + 0.5,
        float(depth_val),
        float(params.get("min_samples_split", 2)),
        float(params.get("min_samples_leaf", 1)),
        float(params.get("ccp_alpha", 0.0)),
    ], dtype=float)


def fitness(params, X_train, y_train, cache):
    """F1 macro médio na validação cruzada, com cache para evitar reavaliações."""
    chave = (
        params["criterion"],
        params["max_depth"],
        params["min_samples_split"],
        params["min_samples_leaf"],
        params["ccp_alpha"],
    )
    if chave not in cache:
        cache[chave] = cross_val_score(
            DecisionTreeClassifier(**params),
            X_train,
            y_train,
            cv=CV,
            scoring="f1_macro",
            n_jobs=-1,
        ).mean()
    return cache[chave]


def algoritmo_genetico(
    X_train,
    y_train,
    cache,
    tam_pop=20,
    n_geracoes=20,
    taxa_cruzamento=0.8,
    taxa_mutacao=0.25,
    tam_torneio=3,
    semente_inicial=None,
    seed=42,
):
    rng = np.random.default_rng(seed)

    limites_inf = np.array([
        0.0,
        LIMITES_MAX_DEPTH[0],
        LIMITES_MIN_SPLIT[0],
        LIMITES_MIN_LEAF[0],
        LIMITES_CCP_ALPHA[0],
    ])
    limites_sup = np.array([
        len(OPCOES_CRITERION) - 1e-9,
        LIMITES_MAX_DEPTH[1],
        LIMITES_MIN_SPLIT[1],
        LIMITES_MIN_LEAF[1],
        LIMITES_CCP_ALPHA[1],
    ])
    amplitude = limites_sup - limites_inf

    # Inicialização da população
    populacao = rng.uniform(limites_inf, limites_sup, size=(tam_pop, len(limites_inf)))
    if semente_inicial is not None:
        populacao[0] = codificar(semente_inicial)

    scores = np.array([fitness(decodificar(ind), X_train, y_train, cache) for ind in populacao])
    melhor_idx = scores.argmax()
    melhor_gene = populacao[melhor_idx].copy()
    melhor_score = float(scores[melhor_idx])

    historico = []

    for gen in range(1, n_geracoes + 1):
        nova_populacao = [melhor_gene.copy()]  # Elitismo (mantém o melhor indivíduo)

        while len(nova_populacao) < tam_pop:
            # Seleção por torneio
            idx_t1 = rng.choice(tam_pop, size=tam_torneio, replace=False)
            pai1 = populacao[idx_t1[scores[idx_t1].argmax()]]

            idx_t2 = rng.choice(tam_pop, size=tam_torneio, replace=False)
            pai2 = populacao[idx_t2[scores[idx_t2].argmax()]]

            # Cruzamento (Crossover uniforme)
            if rng.random() < taxa_cruzamento:
                mascara = rng.random(len(limites_inf)) < 0.5
                filho = np.where(mascara, pai1, pai2)
            else:
                filho = pai1.copy()

            # Mutação Gaussiana
            for g_idx in range(len(limites_inf)):
                if rng.random() < taxa_mutacao:
                    ruido = rng.normal(0, 0.15 * amplitude[g_idx])
                    filho[g_idx] = np.clip(filho[g_idx] + ruido, limites_inf[g_idx], limites_sup[g_idx])

            nova_populacao.append(filho)

        populacao = np.array(nova_populacao)
        scores = np.array([fitness(decodificar(ind), X_train, y_train, cache) for ind in populacao])

        gen_best_idx = scores.argmax()
        if scores[gen_best_idx] > melhor_score:
            melhor_score = float(scores[gen_best_idx])
            melhor_gene = populacao[gen_best_idx].copy()

        historico.append({
            "geracao": gen,
            "melhor_cv_f1_macro": melhor_score,
            "media_cv_f1_macro": float(scores.mean()),
            "melhores_params": str(decodificar(melhor_gene)),
            "avaliacoes_unicas": len(cache),
        })

    return decodificar(melhor_gene), melhor_score, pd.DataFrame(historico)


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
        DecisionTreeClassifier(random_state=SEED),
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

    # 5. Algoritmo Genético (reaproveita cache do Grid e inicia com o melhor do Grid)
    cache = {
        (
            p["criterion"],
            p["max_depth"],
            int(p["min_samples_split"]),
            int(p["min_samples_leaf"]),
            0.0,
        ): float(s)
        for p, s in zip(busca.cv_results_["params"], busca.cv_results_["mean_test_score"])
    }
    n_avaliacoes_grid = len(cache)

    t0 = time.time()
    ag_params, ag_score, historico_ag = algoritmo_genetico(
        X_train,
        y_train,
        cache,
        tam_pop=TAM_POPULACAO,
        n_geracoes=N_GERACOES,
        taxa_cruzamento=TAXA_CRUZAMENTO,
        taxa_mutacao=TAXA_MUTACAO,
        tam_torneio=TAM_TORNEIO,
        semente_inicial=busca.best_params_,
        seed=SEED,
    )
    tempo_ag = time.time() - t0

    print("\nMelhores parâmetros (AG):", ag_params)
    print(f"F1 macro médio na validação cruzada (AG): {ag_score:.4f}")
    print(f"Combinações novas avaliadas pelo AG: {len(cache) - n_avaliacoes_grid}")
    print(f"Tempo do AG: {tempo_ag:.1f}s")

    # 6. Escolha dos melhores hiperparâmetros
    if ag_score > busca.best_score_:
        metodo_vencedor = "AG"
        melhores_params = ag_params
        melhor_cv_f1 = ag_score
    else:
        metodo_vencedor = "Grid"
        melhores_params = dict(busca.best_params_)
        melhores_params["random_state"] = SEED
        melhor_cv_f1 = float(busca.best_score_)

    print(f"\nGrid: {busca.best_params_} -> {busca.best_score_:.4f}")
    print(f"AG  : {ag_params} -> {ag_score:.4f}")
    print(f"Vencedor: {metodo_vencedor}")
    print("Parâmetros escolhidos:", melhores_params)

    # 7. Treino final (treino + validação) e avaliação no teste
    X_train_final = np.vstack([X_train, X_val])
    y_train_final = np.hstack([y_train, y_val])

    modelo_final = DecisionTreeClassifier(**melhores_params)
    modelo_final.fit(X_train_final, y_train_final)
    y_pred = modelo_final.predict(X_test)

    # Linha de base do Grid no teste
    grid_params_final = dict(busca.best_params_)
    grid_params_final["random_state"] = SEED
    modelo_grid = DecisionTreeClassifier(**grid_params_final).fit(X_train_final, y_train_final)
    f1_teste_grid = f1_score(y_test, modelo_grid.predict(X_test), average="macro")

    print("\n=== RELATÓRIO DE CLASSIFICAÇÃO ÁRVORE DE DECISÃO (TESTE V3) ===")
    print(classification_report(y_test, y_pred))

    # 8. SHAP (TreeExplainer - exato e rápido para árvores)
    # Identifica índice da classe positiva (seja 'positive' ou 1)
    classes_modelo = list(modelo_final.classes_)
    idx_pos = classes_modelo.index("positive") if "positive" in classes_modelo else classes_modelo.index(1)

    t0 = time.time()
    explicador = shap.TreeExplainer(modelo_final)
    valores = explicador.shap_values(X_test)
    tempo_shap = time.time() - t0

    # Compatibilidade entre versões do SHAP
    if isinstance(valores, list):
        shap_pos = np.asarray(valores[idx_pos])
    elif valores.ndim == 3:
        shap_pos = valores[:, :, idx_pos]
    else:
        shap_pos = valores

    valor_base = np.atleast_1d(explicador.expected_value)[idx_pos]
    print(f"SHAP (TreeExplainer) calculado em {tempo_shap:.2f}s | formato: {shap_pos.shape}")

    # Verificação da propriedade aditiva: base + soma(SHAP) = probabilidade prevista
    prob_prevista = modelo_final.predict_proba(X_test)[:, idx_pos]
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
    pd.DataFrame(rel).transpose().to_csv(METRICS / "dt_v3_classification_report.csv")

    resumo = {
        "best_params": melhores_params,
        "cv_f1_macro": melhor_cv_f1,
        "test_f1_macro": rel["macro avg"]["f1-score"],
        "test_accuracy": rel["accuracy"],
        "metodo_vencedor": metodo_vencedor,
        "grid_best_params": busca.best_params_,
        "grid_cv_f1_macro": busca.best_score_,
        "grid_test_f1_macro": f1_teste_grid,
        "ag_best_params": ag_params,
        "ag_cv_f1_macro": ag_score,
        "ag_combinacoes_novas": len(cache) - n_avaliacoes_grid,
        "tempo_grid_s": round(tempo_grid, 1),
        "tempo_ag_s": round(tempo_ag, 1),
        "tempo_shap_s": round(tempo_shap, 2),
    }
    with open(METRICS / "dt_v3_resumo.json", "w") as f:
        json.dump(resumo, f, indent=2, default=str)

    pd.DataFrame(busca.cv_results_).to_csv(METRICS / "dt_v3_gridsearch.csv", index=False)
    historico_ag.to_csv(METRICS / "dt_v3_ag_historico.csv", index=False)

    avaliacoes = pd.DataFrame(
        [
            {
                "criterion": c,
                "max_depth": md,
                "min_samples_split": mss,
                "min_samples_leaf": msl,
                "ccp_alpha": alpha,
                "cv_f1_macro": s,
            }
            for (c, md, mss, msl, alpha), s in cache.items()
        ]
    ).sort_values("cv_f1_macro", ascending=False, kind="stable")
    avaliacoes.to_csv(METRICS / "dt_v3_ag_avaliacoes.csv", index=False)

    importancia.to_csv(METRICS / "dt_v3_shap_importancia.csv", index=False)

    # 9c. Salvamento das figuras
    disp = ConfusionMatrixDisplay.from_predictions(y_test, y_pred, cmap="Blues")
    disp.ax_.set_title("Matriz de confusão - Árvore de Decisão (V3)")
    plt.savefig(FIGURES / "dt_v3_matriz_confusao.png", dpi=300, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(7, 4))
    plt.plot(historico_ag["geracao"], historico_ag["melhor_cv_f1_macro"], marker="o", label="Melhor AG")
    plt.plot(historico_ag["geracao"], historico_ag["media_cv_f1_macro"], linestyle=":", label="Média População")
    plt.axhline(busca.best_score_, color="gray", linestyle="--", label="Melhor do Grid")
    plt.xlabel("Geração")
    plt.ylabel("F1 macro médio (CV)")
    plt.title("Convergência do Algoritmo Genético (Árvore de Decisão)")
    plt.legend()
    plt.savefig(FIGURES / "dt_v3_ag_convergencia.png", dpi=300, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(16, 8))
    plot_tree(
        modelo_final,
        max_depth=3,
        feature_names=nomes_features,
        class_names=[str(c) for c in modelo_final.classes_],
        filled=True,
        fontsize=8,
    )
    plt.title("Estrutura Inicial da Árvore de Decisão (Até Profundidade 3)")
    plt.savefig(FIGURES / "dt_v3_arvore_estrutura.png", dpi=300, bbox_inches="tight")
    plt.close()

    shap.summary_plot(shap_pos, X_test, feature_names=nomes_features, max_display=20, show=False)
    plt.title("SHAP - Impacto das dimensões na probabilidade de sentimento positivo")
    plt.savefig(FIGURES / "dt_v3_shap_resumo.png", dpi=300, bbox_inches="tight")
    plt.close()

    shap.summary_plot(
        shap_pos,
        X_test,
        feature_names=nomes_features,
        plot_type="bar",
        max_display=20,
        show=False,
    )
    plt.title("SHAP - Importância média (|SHAP|)")
    plt.savefig(FIGURES / "dt_v3_shap_barras.png", dpi=300, bbox_inches="tight")
    plt.close()

    print(f"\nMétricas salvas em: {METRICS}")
    print(f"Figuras salvas em: {FIGURES}")


if __name__ == "__main__":
    main()