import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data.split import split_data  # noqa: E402

# ---------------------------------------------------------------- Caminhos
INPUT_FILE = PROJECT_ROOT / "data" / "processed" / "IMDB_5k_embeddings_v2.csv"
METRICS = PROJECT_ROOT / "results" / "metrics" / "svm"
FIGURES = PROJECT_ROOT / "results" / "figures" / "svm"
MODELO_PATH = PROJECT_ROOT / "models" / "svm_v3.joblib"

SALVAR_MODELO = False

# ---------------------------------------------------------------- Configurações
COLUNA_ROTULO = "sentiment"
RANDOM_STATE = 42

# Mesma grade da v2: linha de base do PSO.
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

# Espaço de busca do PSO. Cada partícula tem 3 coordenadas:
#   [0] kernel (categórico, arredondado para uma das opções)
#   [1] log10(C)
#   [2] log10(gamma) (só usado pelo rbf)
OPCOES_KERNEL = ["linear", "rbf"]

# No kernel linear, C acima de 1 deixa o treino muito lento (o libsvm demora
# a convergir quando as classes não são separáveis), por isso o limite menor.
LIMITES_LOG_C = {"linear": (-4.0, 0.0), "rbf": (-2.0, 3.0)}
LIMITES_LOG_GAMMA = (-5.0, -1.0)

# As posições são arredondadas para 0,1 em log10 (passos de ~26% em C e gamma),
# o que permite reaproveitar avaliações repetidas pelo cache.
CASAS_LOG = 1

LIMITE_INF = np.array([0.0, min(lim[0] for lim in LIMITES_LOG_C.values()), LIMITES_LOG_GAMMA[0]])
LIMITE_SUP = np.array([
    len(OPCOES_KERNEL) - 1e-9,
    max(lim[1] for lim in LIMITES_LOG_C.values()),
    LIMITES_LOG_GAMMA[1],
])

N_PARTICULAS = 20
N_ITERACOES = 20
SEED = 42

# Mesmos folds para Grid e PSO
CV = StratifiedKFold(n_splits=5)

# SHAP (mesmas configurações do knn_v3)
N_FUNDO = 20       # resumo do treino (k-means) usado como referência no KernelExplainer
N_EXPLICAR = 100   # amostras do teste que serão explicadas
N_SAMPLES = 1000   # avaliações por amostra no KernelExplainer (mais = mais preciso e mais lento)
# Padrão do shap (o mesmo usado no knn_v3): no KernelExplainer, cada amostra
# recebe SHAP diferente de zero em no máximo 10 dimensões.
L1_REG = "num_features(10)"


# ---------------------------------------------------------------- Funções
def carregar_dados(caminho):
    df = pd.read_csv(caminho)

    if COLUNA_ROTULO not in df.columns:
        raise KeyError(f"O arquivo CSV precisa conter a coluna '{COLUNA_ROTULO}'.")

    y = df[COLUNA_ROTULO].values
    X = df.drop(columns=[COLUNA_ROTULO]).values.astype(float)
    return X, y


def criar_modelo(kernel="rbf", C=1.0, gamma="scale"):
    """SVM precedido de padronização (ajustada só com os dados de treino)."""
    return make_pipeline(
        StandardScaler(),
        SVC(kernel=kernel, C=C, gamma=gamma, random_state=RANDOM_STATE),
    )


def treinar(X_train, y_train, kernel="rbf", C=1.0, gamma="scale"):
    modelo = criar_modelo(kernel=kernel, C=C, gamma=gamma)
    modelo.fit(X_train, y_train)
    return modelo


def params_sem_prefixo(params_pipeline):
    """Converte {'svc__C': 1, ...} do GridSearchCV em {'C': 1, ...}."""
    params = {nome.split("__", 1)[1]: valor for nome, valor in params_pipeline.items()}
    params.setdefault("gamma", "scale")
    return params


def chave(params):
    """Identifica uma combinação no cache (C e gamma em log10 arredondado)."""
    log_c = round(float(np.log10(params["C"])), CASAS_LOG)

    if params["kernel"] != "rbf":
        return (params["kernel"], log_c, None)
    if isinstance(params["gamma"], str):
        return (params["kernel"], log_c, params["gamma"])
    return (params["kernel"], log_c, round(float(np.log10(params["gamma"])), CASAS_LOG))


def decodificar(pos):
    """Converte a posição contínua da partícula em hiperparâmetros do SVM."""
    kernel = OPCOES_KERNEL[int(np.clip(np.floor(pos[0]), 0, len(OPCOES_KERNEL) - 1))]
    log_c = float(np.clip(round(pos[1], CASAS_LOG), *LIMITES_LOG_C[kernel]))

    params = {"kernel": kernel, "C": 10 ** log_c, "gamma": "scale"}
    if kernel == "rbf":
        params["gamma"] = 10 ** round(float(pos[2]), CASAS_LOG)
    return params


def codificar(params, n_features):
    """Inverso de decodificar: hiperparâmetros -> posição da partícula."""
    gamma = params.get("gamma", "scale")

    if params["kernel"] != "rbf":
        log_gamma = float(np.mean(LIMITES_LOG_GAMMA))  # ignorado pelo kernel linear
    elif gamma == "scale":
        # Com StandardScaler, gamma="scale" = 1 / (nº de características × variância) ≈ 1 / nº de características
        log_gamma = float(np.log10(1 / n_features))
    else:
        log_gamma = float(np.log10(gamma))

    return np.array([
        OPCOES_KERNEL.index(params["kernel"]) + 0.5,
        np.log10(params["C"]),
        log_gamma,
    ], dtype=float)


def fitness(params, X_train, y_train, cache):
    """F1 macro médio na validação cruzada, com cache para não reavaliar combinações."""
    k = chave(params)
    if k not in cache:
        cache[k] = cross_val_score(
            criar_modelo(**params),
            X_train, y_train,
            cv=CV, scoring="f1_macro", n_jobs=-1,
        ).mean()
    return cache[k]


def rodar_grid(X_train, y_train):
    """GridSearchCV com a grade da v2 (linha de base)."""
    grade_pipeline = [{f"svc__{nome}": valores for nome, valores in g.items()} for g in GRADE]
    busca = GridSearchCV(
        criar_modelo(),
        param_grid=grade_pipeline,
        cv=CV,
        scoring="f1_macro",
        n_jobs=-1,
    )
    busca.fit(X_train, y_train)
    return busca


def cache_do_grid(busca):
    """Cache inicial do PSO com tudo que o Grid já avaliou."""
    return {
        chave(params_sem_prefixo(p)): float(s)
        for p, s in zip(busca.cv_results_["params"], busca.cv_results_["mean_test_score"])
    }


def pso(X_train, y_train, cache, n_particulas=20, n_iteracoes=20, inercia=0.7,
        c1=1.5, c2=1.5, semente_inicial=None, seed=42):
    rng = np.random.default_rng(seed)
    amplitude = LIMITE_SUP - LIMITE_INF

    pos = rng.uniform(LIMITE_INF, LIMITE_SUP, size=(n_particulas, 3))
    if semente_inicial is not None:
        pos[0] = codificar(semente_inicial, X_train.shape[1])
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


def escolher_melhor(busca, pso_params, pso_score):
    """Escolhe só pelo F1 da validação cruzada; em empate, fica o Grid."""
    if pso_score > busca.best_score_:
        return "PSO", pso_params, pso_score
    return "Grid", params_sem_prefixo(busca.best_params_), float(busca.best_score_)


def tabela_avaliacoes(cache):
    linhas = []
    for (kernel, log_c, gamma), score in cache.items():
        if gamma is None:
            gamma = "-"
        elif not isinstance(gamma, str):
            gamma = 10 ** gamma
        linhas.append({"kernel": kernel, "C": 10 ** log_c, "gamma": gamma, "cv_f1_macro": score})

    return (
        pd.DataFrame(linhas)
        .sort_values("cv_f1_macro", ascending=False, kind="stable")
        .reset_index(drop=True)
    )


def plotar_mapa_rbf(avaliacoes, melhores_params):
    """Dispersão das combinações rbf avaliadas (Grid + PSO), coloridas pelo F1 de CV."""
    rbf = avaliacoes[(avaliacoes["kernel"] == "rbf") & (avaliacoes["gamma"] != "scale")].copy()
    rbf["gamma"] = rbf["gamma"].astype(float)

    fig, ax = plt.subplots(figsize=(7, 5))
    pontos = ax.scatter(rbf["C"], rbf["gamma"], c=rbf["cv_f1_macro"], cmap="viridis", s=40)
    if melhores_params["kernel"] == "rbf" and not isinstance(melhores_params["gamma"], str):
        ax.scatter(melhores_params["C"], melhores_params["gamma"], marker="*", s=300,
                   color="red", edgecolor="black", label="Escolhido")
        ax.legend()
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("C")
    ax.set_ylabel("gamma")
    ax.set_title("Combinações rbf avaliadas - F1 macro (CV)")
    fig.colorbar(pontos, ax=ax, label="F1 macro (CV)")
    return fig


def funcao_decisao_rapida(modelo, tamanho_lote=2000):
    """Mesma saída de modelo.decision_function, calculada com operações de matriz.

    O KernelExplainer chama o modelo milhões de vezes. O decision_function do
    scikit-learn (libsvm) usa um núcleo só e levaria cerca de 30 minutos; aqui a
    conta do kernel rbf é feita com NumPy, que usa todos os núcleos:
        f(x) = soma_i coef_i * exp(-gamma * ||x - sv_i||²) + b
    """
    scaler, svc = modelo[0], modelo[-1]
    vetores = svc.support_vectors_          # já na escala padronizada
    coef = svc.dual_coef_[0]
    intercepto = svc.intercept_[0]
    gamma = svc._gamma                       # valor numérico usado no treino (resolve gamma="scale")
    norma_vetores = (vetores ** 2).sum(axis=1)

    def f(X):
        X = scaler.transform(np.asarray(X, dtype=float))
        saida = np.empty(len(X))
        for inicio in range(0, len(X), tamanho_lote):
            lote = X[inicio:inicio + tamanho_lote]
            dist2 = (lote ** 2).sum(axis=1)[:, None] - 2 * lote @ vetores.T + norma_vetores[None, :]
            saida[inicio:inicio + tamanho_lote] = np.exp(-gamma * np.maximum(dist2, 0)) @ coef + intercepto
        return saida

    return f


def explicar_shap(modelo, X_fundo, X_explicar, seed=SEED):
    """Valores SHAP da decision_function do SVM (positivo = sentimento positivo).

    - kernel linear: LinearExplainer, exato e rápido (a saída é uma soma ponderada
      das dimensões padronizadas).
    - kernel rbf: KernelExplainer, aproximado, com as mesmas configurações do knn_v3.

    Retorna (valores SHAP com formato (amostras, dimensões), valor de referência,
    nome do explicador).
    """
    scaler, svc = modelo[0], modelo[-1]

    if svc.kernel == "linear":
        # Os valores na escala padronizada são os mesmos da escala original,
        # porque a padronização é feita dimensão a dimensão.
        mascara = shap.maskers.Independent(scaler.transform(X_fundo), max_samples=len(X_fundo))
        explicador = shap.LinearExplainer((svc.coef_[0], svc.intercept_[0]), mascara)
        valores = explicador.shap_values(scaler.transform(X_explicar))
        nome = "LinearExplainer (exato)"
    else:
        f = funcao_decisao_rapida(modelo)
        if not np.allclose(f(X_explicar), modelo.decision_function(X_explicar), rtol=1e-6, atol=1e-6):
            raise RuntimeError("A função de decisão rápida não reproduz modelo.decision_function.")

        np.random.seed(seed)  # o KernelExplainer sorteia as combinações com np.random
        explicador = shap.KernelExplainer(f, shap.kmeans(X_fundo, N_FUNDO))
        valores = explicador.shap_values(X_explicar, nsamples=N_SAMPLES, l1_reg=L1_REG, silent=True)
        nome = "KernelExplainer (aproximado)"

    # Compatibilidade entre versões do shap (lista ou array 3D)
    if isinstance(valores, list):
        valores = valores[0]
    valores = np.asarray(valores)
    if valores.ndim == 3:
        valores = valores[:, :, 0]

    valor_base = float(np.atleast_1d(explicador.expected_value)[0])
    return valores, valor_base, nome


def tabela_importancia(valores_shap, nomes_features):
    return (
        pd.DataFrame({
            "feature": nomes_features,
            "shap_medio_abs": np.abs(valores_shap).mean(axis=0),
        })
        .sort_values("shap_medio_abs", ascending=False, kind="stable")
        .reset_index(drop=True)
    )


def main():
    if not INPUT_FILE.exists():
        print(f"Erro: Arquivo não encontrado em: {INPUT_FILE}")
        print("Gere os embeddings v2 (src/preprocessing/embedding_v2.py) antes de rodar este arquivo.")
        sys.exit(1)

    # 1-2. Carregamento e separação X / y
    X, y = carregar_dados(INPUT_FILE)
    print(X.shape, y.shape)
    print(np.unique(y, return_counts=True))

    # 3. Divisão treino / validação / teste
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)
    print("Treinamento:", X_train.shape)
    print("Validação:", X_val.shape)
    print("Teste:", X_test.shape)

    # 4. GridSearchCV (linha de base)
    t0 = time.time()
    busca = rodar_grid(X_train, y_train)
    tempo_grid = time.time() - t0
    grid_params = params_sem_prefixo(busca.best_params_)

    print("\nMelhores parâmetros (Grid):", grid_params)
    print(f"F1 macro médio na validação cruzada (Grid): {busca.best_score_:.4f}")
    print(f"Tempo do Grid: {tempo_grid:.1f}s")

    # 5. PSO (reaproveita as avaliações do Grid e começa no melhor ponto dele)
    cache = cache_do_grid(busca)
    n_avaliacoes_grid = len(cache)

    print("\nRodando PSO (pode demorar alguns minutos)...")
    t0 = time.time()
    pso_params, pso_score, historico_pso = pso(
        X_train, y_train, cache,
        n_particulas=N_PARTICULAS,
        n_iteracoes=N_ITERACOES,
        semente_inicial=grid_params,
        seed=SEED,
    )
    tempo_pso = time.time() - t0

    print("Melhores parâmetros (PSO):", pso_params)
    print(f"F1 macro médio na validação cruzada (PSO): {pso_score:.4f}")
    print(f"Combinações novas avaliadas pelo PSO: {len(cache) - n_avaliacoes_grid}")
    print(f"Tempo do PSO: {tempo_pso:.1f}s")

    # 6. Escolha dos melhores hiperparâmetros
    metodo_vencedor, melhores_params, melhor_cv_f1 = escolher_melhor(busca, pso_params, pso_score)

    print(f"\nGrid: {grid_params} -> {busca.best_score_:.4f}")
    print(f"PSO : {pso_params} -> {pso_score:.4f}")
    print(f"Vencedor: {metodo_vencedor}")
    print("Parâmetros escolhidos:", melhores_params)

    # 7. Treino final (treino + validação) e avaliação no teste
    X_train_final = np.vstack([X_train, X_val])
    y_train_final = np.hstack([y_train, y_val])

    modelo_final = treinar(X_train_final, y_train_final, **melhores_params)
    y_pred = modelo_final.predict(X_test)

    # Linha de base: melhor do Grid, mesmo procedimento de treino final
    modelo_grid = treinar(X_train_final, y_train_final, **grid_params)
    f1_teste_grid = f1_score(y_test, modelo_grid.predict(X_test), average="macro")

    print("\n=== RELATÓRIO DE CLASSIFICAÇÃO SVM (TESTE V3) ===")
    print(classification_report(y_test, y_pred))

    # 8. SHAP
    rng = np.random.default_rng(SEED)
    idx_explicar = rng.choice(len(X_test), size=min(N_EXPLICAR, len(X_test)), replace=False)
    X_explicar = X_test[idx_explicar]
    nomes_features = [f"emb_{i}" for i in range(X.shape[1])]

    print("Calculando SHAP (pode demorar)...")
    t0 = time.time()
    shap_valores, valor_base, explicador_shap = explicar_shap(modelo_final, X_train_final, X_explicar)
    tempo_shap = time.time() - t0
    print(f"SHAP ({explicador_shap}) calculado em {tempo_shap:.1f}s | formato: {shap_valores.shape}")

    # Verificação da propriedade aditiva: base + soma(SHAP) = saída do decision_function
    saida_prevista = modelo_final.decision_function(X_explicar)
    saida_reconstruida = valor_base + shap_valores.sum(axis=1)
    print("Maior diferença (previsto vs reconstruído):", np.abs(saida_prevista - saida_reconstruida).max())

    importancia = tabela_importancia(shap_valores, nomes_features)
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
    pd.DataFrame(rel).transpose().to_csv(METRICS / "svm_v3_classification_report.csv")

    resumo = {
        "best_params": melhores_params,
        "cv_f1_macro": melhor_cv_f1,
        "test_f1_macro": rel["macro avg"]["f1-score"],
        "test_accuracy": rel["accuracy"],
        "metodo_vencedor": metodo_vencedor,
        "grid_best_params": grid_params,
        "grid_cv_f1_macro": busca.best_score_,
        "grid_test_f1_macro": f1_teste_grid,
        "pso_best_params": pso_params,
        "pso_cv_f1_macro": pso_score,
        "pso_combinacoes_novas": len(cache) - n_avaliacoes_grid,
        "tempo_grid_s": round(tempo_grid, 1),
        "tempo_pso_s": round(tempo_pso, 1),
        "shap_explicador": explicador_shap,
        "tempo_shap_s": round(tempo_shap, 1),
    }
    with open(METRICS / "svm_v3_resumo.json", "w") as f:
        json.dump(resumo, f, indent=2, default=str)

    pd.DataFrame(busca.cv_results_).to_csv(METRICS / "svm_v3_gridsearch.csv", index=False)
    historico_pso.to_csv(METRICS / "svm_v3_pso_historico.csv", index=False)
    avaliacoes = tabela_avaliacoes(cache)
    avaliacoes.to_csv(METRICS / "svm_v3_pso_avaliacoes.csv", index=False)
    importancia.to_csv(METRICS / "svm_v3_shap_importancia.csv", index=False)

    # 9c. Salvamento das figuras
    disp = ConfusionMatrixDisplay.from_predictions(y_test, y_pred, cmap="Blues")
    disp.ax_.set_title("Matriz de confusão - SVM")
    plt.savefig(FIGURES / "svm_v3_matriz_confusao.png", dpi=300, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(7, 4))
    plt.plot(historico_pso["iteracao"], historico_pso["melhor_cv_f1_macro"], marker="o")
    plt.axhline(busca.best_score_, color="gray", linestyle="--", label="Melhor do Grid")
    plt.xlabel("Iteração")
    plt.ylabel("F1 macro médio (CV)")
    plt.title("Convergência do PSO")
    plt.legend()
    plt.savefig(FIGURES / "svm_v3_pso_convergencia.png", dpi=300, bbox_inches="tight")
    plt.close()

    fig_mapa = plotar_mapa_rbf(avaliacoes, melhores_params)
    fig_mapa.savefig(FIGURES / "svm_v3_pso_mapa_rbf.png", dpi=300, bbox_inches="tight")
    plt.close(fig_mapa)

    shap.summary_plot(shap_valores, X_explicar, feature_names=nomes_features, max_display=20, show=False)
    plt.title("SHAP - impacto das dimensões na decisão do SVM (positivo)")
    plt.savefig(FIGURES / "svm_v3_shap_resumo.png", dpi=300, bbox_inches="tight")
    plt.close()

    shap.summary_plot(shap_valores, X_explicar, feature_names=nomes_features,
                      plot_type="bar", max_display=20, show=False)
    plt.title("SHAP - importância média (|SHAP|)")
    plt.savefig(FIGURES / "svm_v3_shap_barras.png", dpi=300, bbox_inches="tight")
    plt.close()

    print(f"\nMétricas salvas em: {METRICS}")
    print(f"Figuras salvas em: {FIGURES}")


if __name__ == "__main__":
    main()
