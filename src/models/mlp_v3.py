"""MLP v3: GridSearch (linha de base) + PSO nos hiperparâmetros e SHAP no modelo final.

A rede é a mesma da v2 (src/models/mlp_v2.py): uma camada oculta, sigmoid em
todos os neurônios e parada antecipada pela perda no conjunto de validação.

O que muda:
- Grid (mesma grade da v2) + PSO procurando `n_oculta` e `eta` em valores contínuos
  (escala logarítmica), em vez de só nos 9 pontos da grade.
- SHAP (KernelExplainer) explicando quais dimensões do embedding pesam na decisão.

Fitness: F1 macro no conjunto de validação, como na v2. Não usamos validação
cruzada (como no SVM v3) porque cada treino da MLP leva de segundos a quase um
minuto; com 5 folds a busca passaria de 1 hora para várias horas.
"""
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

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data.split import split_data  # noqa: E402
from models.mlp_v2 import MLP, perda  # noqa: E402

# ---------------------------------------------------------------- Caminhos
INPUT_FILE = PROJECT_ROOT / "data" / "processed" / "IMDB_5k_embeddings_v2.csv"
METRICS = PROJECT_ROOT / "results" / "metrics" / "mlp"
FIGURES = PROJECT_ROOT / "results" / "figures" / "mlp"
MODELO_PATH = PROJECT_ROOT / "models" / "mlp_v3.joblib"

SALVAR_MODELO = False

# ---------------------------------------------------------------- Configurações
COLUNA_ROTULO = "sentiment"
SEED = 42

# Mesma grade da v2: linha de base do PSO.
GRADE = {
    "n_oculta": [16, 32, 64],
    "eta": [0.1, 0.5, 1.0],
}

# Treino de cada candidato (iguais aos da v2)
EPOCAS_MAX = 10000
PACIENCIA = 200

# Espaço de busca do PSO. Cada partícula tem 2 coordenadas:
#   [0] log2(n_oculta)  -> de 4 a 128 neurônios
#   [1] log10(eta)      -> de 0,1 a ~3,2
LIMITE_INF = np.array([2.0, -1.0])
LIMITE_SUP = np.array([7.0, 0.5])

# Arredondamento das posições (permite reaproveitar avaliações pelo cache):
#   log2(n_oculta) em passos de 0,5 -> 4, 6, 8, 11, 16, 23, 32, 45, 64, 91, 128
#   log10(eta) em passos de 0,1     -> passos de ~26% na taxa de aprendizado
PASSO_LOG2_N = 0.5
CASAS_LOG_ETA = 1

# Cada treino leva de segundos a ~1 minuto, por isso o enxame é menor que no SVM v3.
N_PARTICULAS = 10
N_ITERACOES = 10

# SHAP (mesmas configurações do knn_v3 e do svm_v3)
N_FUNDO = 20       # resumo do treino (k-means) usado como referência no KernelExplainer
N_EXPLICAR = 100   # amostras do teste que serão explicadas
N_SAMPLES = 1000   # avaliações por amostra no KernelExplainer (mais = mais preciso e mais lento)
L1_REG = "num_features(10)"


# ---------------------------------------------------------------- Funções
def carregar_dados(caminho):
    df = pd.read_csv(caminho)

    if COLUNA_ROTULO not in df.columns:
        raise KeyError(f"O arquivo CSV precisa conter a coluna '{COLUNA_ROTULO}'.")

    y = df[COLUNA_ROTULO].values
    X = df.drop(columns=[COLUNA_ROTULO]).values.astype(float)
    return X, y


def treinar(X_train, y_train, X_val, y_val, n_oculta=16, eta=0.1):
    """Treina a MLP da v2 com parada antecipada na validação."""
    modelo = MLP(n_oculta=int(n_oculta), eta=float(eta), epocas_max=EPOCAS_MAX,
                 paciencia=PACIENCIA, semente=SEED)
    return modelo.fit(X_train, y_train, X_val, y_val)


def chave(params):
    """Identifica uma combinação no cache."""
    return (int(params["n_oculta"]), round(float(np.log10(params["eta"])), CASAS_LOG_ETA))


def decodificar(pos):
    """Converte a posição contínua da partícula em hiperparâmetros da MLP."""
    log2_n = np.clip(round(pos[0] / PASSO_LOG2_N) * PASSO_LOG2_N, LIMITE_INF[0], LIMITE_SUP[0])
    log_eta = np.clip(round(float(pos[1]), CASAS_LOG_ETA), LIMITE_INF[1], LIMITE_SUP[1])
    return {"n_oculta": int(round(2 ** log2_n)), "eta": float(round(10 ** log_eta, 4))}


def codificar(params):
    """Inverso de decodificar: hiperparâmetros -> posição da partícula."""
    return np.array([np.log2(params["n_oculta"]), np.log10(params["eta"])], dtype=float)


def avaliar(params, X_train, y_train, X_val, y_val, cache, modelos):
    """F1 macro na validação, com cache para não treinar a mesma combinação duas vezes."""
    k = chave(params)
    if k not in cache:
        t0 = time.time()
        modelo = treinar(X_train, y_train, X_val, y_val, **params)
        proba_val = modelo.predict_proba(X_val)
        cache[k] = {
            "n_oculta": params["n_oculta"],
            "eta": params["eta"],
            "val_f1_macro": float(f1_score(y_val, (proba_val >= 0.5).astype(int), average="macro")),
            "val_perda": float(perda(proba_val, y_val)),
            "melhor_epoca": int(modelo.melhor_epoca),
            "tempo_s": round(time.time() - t0, 1),
        }
        modelos[k] = modelo
    return cache[k]


def pontuacao(resultado):
    """F1 macro decide; em empate, a menor perda de validação desempata.

    Com ~750 exemplos de validação o F1 muda em degraus e muitas combinações
    empatam (veja mlp_v2_gridsearch.csv). O desempate pela perda dá ao PSO uma
    direção para seguir mesmo quando o F1 não muda.
    """
    return (resultado["val_f1_macro"], -resultado["val_perda"])


def rodar_grid(X_train, y_train, X_val, y_val, cache, modelos, verbose=True):
    """Avalia a grade da v2 e devolve (melhores parâmetros, resultado)."""
    melhor_params, melhor_res = None, None
    for n_oculta in GRADE["n_oculta"]:
        for eta in GRADE["eta"]:
            params = {"n_oculta": n_oculta, "eta": eta}
            res = avaliar(params, X_train, y_train, X_val, y_val, cache, modelos)
            if verbose:
                print(f"  n_oculta={n_oculta:3d} | eta={eta:<4} | F1 val={res['val_f1_macro']:.4f} "
                      f"| perda val={res['val_perda']:.4f} | época={res['melhor_epoca']:5d} "
                      f"| {res['tempo_s']:.1f}s")
            if melhor_res is None or pontuacao(res) > pontuacao(melhor_res):
                melhor_params, melhor_res = params, res
    return melhor_params, melhor_res


def pso(X_train, y_train, X_val, y_val, cache, modelos, n_particulas=N_PARTICULAS,
        n_iteracoes=N_ITERACOES, inercia=0.7, c1=1.5, c2=1.5, semente_inicial=None,
        seed=SEED, verbose=True):
    rng = np.random.default_rng(seed)
    amplitude = LIMITE_SUP - LIMITE_INF

    def nota(p):
        return pontuacao(avaliar(decodificar(p), X_train, y_train, X_val, y_val, cache, modelos))

    pos = rng.uniform(LIMITE_INF, LIMITE_SUP, size=(n_particulas, 2))
    if semente_inicial is not None:
        pos[0] = codificar(semente_inicial)
    vel = rng.uniform(-0.1 * amplitude, 0.1 * amplitude, size=pos.shape)

    pbest = pos.copy()
    pbest_nota = [nota(p) for p in pos]
    g = max(range(n_particulas), key=lambda i: pbest_nota[i])
    gbest, gbest_nota = pbest[g].copy(), pbest_nota[g]

    historico = []
    t0 = time.time()
    for it in range(1, n_iteracoes + 1):
        r1, r2 = rng.random(pos.shape), rng.random(pos.shape)
        vel = inercia * vel + c1 * r1 * (pbest - pos) + c2 * r2 * (gbest - pos)
        vel = np.clip(vel, -0.2 * amplitude, 0.2 * amplitude)
        pos = np.clip(pos + vel, LIMITE_INF, LIMITE_SUP)

        for i, p in enumerate(pos):
            s = nota(p)
            if s > pbest_nota[i]:
                pbest[i], pbest_nota[i] = p.copy(), s

        g = max(range(n_particulas), key=lambda i: pbest_nota[i])
        if pbest_nota[g] > gbest_nota:
            gbest, gbest_nota = pbest[g].copy(), pbest_nota[g]

        historico.append({
            "iteracao": it,
            "melhor_val_f1_macro": gbest_nota[0],
            "melhor_val_perda": -gbest_nota[1],
            "melhores_params": str(decodificar(gbest)),
            "avaliacoes_unicas": len(cache),
        })
        if verbose:
            print(f"  iteração {it:2d}/{n_iteracoes} | melhor F1 val={gbest_nota[0]:.4f} "
                  f"| {decodificar(gbest)} | {len(cache)} combinações | {time.time() - t0:.0f}s")

    melhor = decodificar(gbest)
    return melhor, cache[chave(melhor)], pd.DataFrame(historico)


def escolher_melhor(grid_params, grid_res, pso_params, pso_res):
    """Escolhe pelo F1 na validação (desempate pela perda); em empate total, fica o Grid."""
    if pontuacao(pso_res) > pontuacao(grid_res):
        return "PSO", pso_params, pso_res
    return "Grid", grid_params, grid_res


def tabela_avaliacoes(cache):
    return (
        pd.DataFrame(list(cache.values()))
        .sort_values(["val_f1_macro", "val_perda"], ascending=[False, True], kind="stable")
        .reset_index(drop=True)
    )


def plotar_mapa(avaliacoes, melhores_params):
    """Dispersão das combinações avaliadas (Grid + PSO), coloridas pelo F1 de validação."""
    fig, ax = plt.subplots(figsize=(7, 5))
    pontos = ax.scatter(avaliacoes["n_oculta"], avaliacoes["eta"], c=avaliacoes["val_f1_macro"],
                        cmap="viridis", s=50)
    ax.scatter(melhores_params["n_oculta"], melhores_params["eta"], marker="*", s=300,
               color="red", edgecolor="black", label="Escolhido")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("Neurônios na camada oculta (n_oculta)")
    ax.set_ylabel("Taxa de aprendizado (eta)")
    ax.set_title("Combinações avaliadas - F1 macro (validação)")
    ax.legend()
    fig.colorbar(pontos, ax=ax, label="F1 macro (validação)")
    return fig


def funcao_logit(modelo):
    """Saída da rede antes da sigmoid final (positivo = sentimento positivo).

    Explicamos o logit, e não a probabilidade, pelo mesmo motivo do SVM v3 usar a
    decision_function: a soma dos valores SHAP reconstrói essa saída e a escala
    não fica achatada perto de 0 e 1.
    """
    def f(X):
        A1, _ = modelo._forward(np.asarray(X, dtype=float))
        return (A1 @ modelo.W2 + modelo.b2).ravel()
    return f


def explicar_shap(modelo, X_fundo, X_explicar, seed=SEED):
    """Valores SHAP (KernelExplainer) do logit da MLP.

    A MLP não é linear, então não existe explicador exato e rápido como o
    LinearExplainer; o KernelExplainer usa as mesmas configurações do knn_v3 e do
    svm_v3. O forward da rede é barato, então o cálculo leva poucos minutos.

    Retorna (valores SHAP com formato (amostras, dimensões), valor de referência).
    """
    f = funcao_logit(modelo)
    np.random.seed(seed)  # o KernelExplainer sorteia as combinações com np.random
    explicador = shap.KernelExplainer(f, shap.kmeans(X_fundo, N_FUNDO))
    valores = explicador.shap_values(X_explicar, nsamples=N_SAMPLES, l1_reg=L1_REG, silent=True)

    # Compatibilidade entre versões do shap (lista ou array 3D)
    if isinstance(valores, list):
        valores = valores[0]
    valores = np.asarray(valores)
    if valores.ndim == 3:
        valores = valores[:, :, 0]

    valor_base = float(np.atleast_1d(explicador.expected_value)[0])
    return valores, valor_base


def tabela_importancia(valores_shap, nomes_features):
    return (
        pd.DataFrame({
            "feature": nomes_features,
            "shap_medio_abs": np.abs(valores_shap).mean(axis=0),
        })
        .sort_values("shap_medio_abs", ascending=False, kind="stable")
        .reset_index(drop=True)
    )


def main(input_file=INPUT_FILE, n_particulas=N_PARTICULAS, n_iteracoes=N_ITERACOES,
         n_explicar=N_EXPLICAR, metrics_dir=METRICS, figures_dir=FIGURES):
    input_file = Path(input_file)
    if not input_file.exists():
        print(f"Erro: Arquivo não encontrado em: {input_file}")
        print("Gere os embeddings v2 (notebooks/03_embedding_v2.ipynb) antes de rodar este arquivo.")
        sys.exit(1)

    # 1-2. Carregamento e separação X / y
    X, y = carregar_dados(input_file)
    print(X.shape, y.shape)
    print(np.unique(y, return_counts=True))

    # 3. Divisão treino / validação / teste
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)
    print("Treinamento:", X_train.shape)
    print("Validação:", X_val.shape)
    print("Teste:", X_test.shape)

    cache, modelos = {}, {}

    # 4. Grid (linha de base, mesma grade da v2)
    print("\nGrid (mesma grade da v2):")
    t0 = time.time()
    grid_params, grid_res = rodar_grid(X_train, y_train, X_val, y_val, cache, modelos)
    tempo_grid = time.time() - t0
    n_avaliacoes_grid = len(cache)
    print(f"Melhores parâmetros (Grid): {grid_params} -> F1 val={grid_res['val_f1_macro']:.4f}")
    print(f"Tempo do Grid: {tempo_grid:.1f}s")

    # 5. PSO (reaproveita as avaliações do Grid e começa no melhor ponto dele)
    print(f"\nRodando PSO ({n_particulas} partículas x {n_iteracoes} iterações)...")
    t0 = time.time()
    pso_params, pso_res, historico_pso = pso(
        X_train, y_train, X_val, y_val, cache, modelos,
        n_particulas=n_particulas, n_iteracoes=n_iteracoes,
        semente_inicial=grid_params, seed=SEED,
    )
    tempo_pso = time.time() - t0
    print(f"Melhores parâmetros (PSO): {pso_params} -> F1 val={pso_res['val_f1_macro']:.4f}")
    print(f"Combinações novas avaliadas pelo PSO: {len(cache) - n_avaliacoes_grid}")
    print(f"Tempo do PSO: {tempo_pso:.1f}s")

    # 6. Escolha
    metodo_vencedor, melhores_params, melhor_res = escolher_melhor(grid_params, grid_res, pso_params, pso_res)
    print(f"\nVencedor: {metodo_vencedor} -> {melhores_params}")

    # 7. Avaliação no teste. Como na v2, o modelo final é o treinado no treino com
    #    parada antecipada na validação (a validação não entra no treino porque é ela
    #    que decide quando parar).
    modelo_final = modelos[chave(melhores_params)]
    y_pred = modelo_final.predict(X_test)
    f1_teste_grid = f1_score(y_test, modelos[chave(grid_params)].predict(X_test), average="macro")

    print("\n=== RELATÓRIO DE CLASSIFICAÇÃO MLP (TESTE V3) ===")
    print(classification_report(y_test, y_pred))

    # 8. SHAP
    rng = np.random.default_rng(SEED)
    idx_explicar = rng.choice(len(X_test), size=min(n_explicar, len(X_test)), replace=False)
    X_explicar = X_test[idx_explicar]
    nomes_features = [f"emb_{i}" for i in range(X.shape[1])]

    print("Calculando SHAP...")
    t0 = time.time()
    shap_valores, valor_base = explicar_shap(modelo_final, X_train, X_explicar)
    tempo_shap = time.time() - t0
    print(f"SHAP calculado em {tempo_shap:.1f}s | formato: {shap_valores.shape}")

    saida_prevista = funcao_logit(modelo_final)(X_explicar)
    print("Maior diferença (logit previsto vs base + soma SHAP):",
          np.abs(saida_prevista - (valor_base + shap_valores.sum(axis=1))).max())

    importancia = tabela_importancia(shap_valores, nomes_features)
    print("\nTop 10 dimensões do embedding por importância SHAP:")
    print(importancia.head(10).to_string())

    # 9a. Modelo (opcional)
    if SALVAR_MODELO:
        MODELO_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(modelo_final, MODELO_PATH)
        print(f"Modelo salvo em: {MODELO_PATH}")

    # 9b. Métricas
    metrics_dir, figures_dir = Path(metrics_dir), Path(figures_dir)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    rel = classification_report(y_test, y_pred, output_dict=True)
    pd.DataFrame(rel).transpose().to_csv(metrics_dir / "mlp_v3_classification_report.csv")

    resumo = {
        "best_params": melhores_params,
        "val_f1_macro": melhor_res["val_f1_macro"],
        "test_f1_macro": rel["macro avg"]["f1-score"],
        "test_accuracy": rel["accuracy"],
        "melhor_epoca": melhor_res["melhor_epoca"],
        "metodo_vencedor": metodo_vencedor,
        "grid_best_params": grid_params,
        "grid_val_f1_macro": grid_res["val_f1_macro"],
        "grid_test_f1_macro": f1_teste_grid,
        "pso_best_params": pso_params,
        "pso_val_f1_macro": pso_res["val_f1_macro"],
        "pso_combinacoes_novas": len(cache) - n_avaliacoes_grid,
        "tempo_grid_s": round(tempo_grid, 1),
        "tempo_pso_s": round(tempo_pso, 1),
        "shap_explicador": "KernelExplainer (aproximado, saída = logit)",
        "tempo_shap_s": round(tempo_shap, 1),
    }
    with open(metrics_dir / "mlp_v3_resumo.json", "w") as f:
        json.dump(resumo, f, indent=2, default=str)

    avaliacoes = tabela_avaliacoes(cache)
    avaliacoes.to_csv(metrics_dir / "mlp_v3_avaliacoes.csv", index=False)
    historico_pso.to_csv(metrics_dir / "mlp_v3_pso_historico.csv", index=False)
    importancia.to_csv(metrics_dir / "mlp_v3_shap_importancia.csv", index=False)

    # 9c. Figuras
    disp = ConfusionMatrixDisplay.from_predictions(y_test, y_pred, cmap="Blues")
    disp.ax_.set_title("Matriz de confusão - MLP v3")
    plt.savefig(figures_dir / "mlp_v3_matriz_confusao.png", dpi=300, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(7, 4))
    plt.plot(historico_pso["iteracao"], historico_pso["melhor_val_f1_macro"], marker="o")
    plt.axhline(grid_res["val_f1_macro"], color="gray", linestyle="--", label="Melhor do Grid")
    plt.xlabel("Iteração")
    plt.ylabel("F1 macro (validação)")
    plt.title("Convergência do PSO")
    plt.legend()
    plt.savefig(figures_dir / "mlp_v3_pso_convergencia.png", dpi=300, bbox_inches="tight")
    plt.close()

    fig_mapa = plotar_mapa(avaliacoes, melhores_params)
    fig_mapa.savefig(figures_dir / "mlp_v3_pso_mapa.png", dpi=300, bbox_inches="tight")
    plt.close(fig_mapa)

    fig, ax = plt.subplots()
    ax.plot(modelo_final.hist_treino, label="Treino")
    ax.plot(modelo_final.hist_val, label="Validação")
    ax.axvline(modelo_final.melhor_epoca, color="gray", linestyle="--", label="Melhor época")
    ax.set_xlabel("Época")
    ax.set_ylabel("Perda")
    ax.set_title("Curva de aprendizado - MLP v3")
    ax.legend()
    fig.savefig(figures_dir / "mlp_v3_curva_aprendizado.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    shap.summary_plot(shap_valores, X_explicar, feature_names=nomes_features, max_display=20, show=False)
    plt.title("SHAP - impacto das dimensões na decisão da MLP (positivo)")
    plt.savefig(figures_dir / "mlp_v3_shap_resumo.png", dpi=300, bbox_inches="tight")
    plt.close()

    shap.summary_plot(shap_valores, X_explicar, feature_names=nomes_features,
                      plot_type="bar", max_display=20, show=False)
    plt.title("SHAP - importância média (|SHAP|)")
    plt.savefig(figures_dir / "mlp_v3_shap_barras.png", dpi=300, bbox_inches="tight")
    plt.close()

    print(f"\nMétricas salvas em: {metrics_dir}")
    print(f"Figuras salvas em: {figures_dir}")
    return resumo


if __name__ == "__main__":
    main()
