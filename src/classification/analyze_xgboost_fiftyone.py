"""Análise do classificador XGBoost com FiftyOne.

Gera relatórios de feature importance, correlação entre features,
e lança sessão FiftyOne para explorar visualmente os erros do modelo.
"""

import argparse
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix


def parse_args():
    parser = argparse.ArgumentParser(description="Análise do XGBoost com FiftyOne.")
    parser.add_argument(
        "--features-csv",
        default="data/datasets/classifications/geometric_features.csv",
        help="CSV com features geométricas.",
    )
    parser.add_argument("--models-dir", default="models/xgboost", help="Diretório com artefatos do modelo.")
    parser.add_argument("--output-dir", default="outputs/xgboost_analysis", help="Diretório de saída das análises.")
    parser.add_argument("--top-k", type=int, default=25, help="Número de top features para exibir.")
    parser.add_argument("--launch-fiftyone", action="store_true", help="Lançar sessão FiftyOne interativa.")
    return parser.parse_args()


def load_artifacts(models_dir: Path):
    """Carrega modelo, label encoder, imputer e feature columns."""
    model = joblib.load(models_dir / "xgboost_cow_id.pkl")
    label_encoder = joblib.load(models_dir / "xgb_label_encoder.pkl")
    imputer = joblib.load(models_dir / "xgb_imputer.pkl")

    feat_cols_path = models_dir / "xgb_feature_columns.json"
    with open(feat_cols_path, encoding="utf-8") as f:
        feat_cols = json.load(f)["feature_columns"]

    return model, label_encoder, imputer, feat_cols


def feature_columns_from_df(df: pd.DataFrame):
    """Retorna colunas numéricas de features (excluindo metadados)."""
    excluded = {"image_path", "payload_path", "class_name", "cow_id", "fold", "split"}
    candidates = [col for col in df.columns if col not in excluded]
    return [col for col in candidates if pd.api.types.is_numeric_dtype(df[col])]


def analyze_feature_importance(model, feat_cols, output_dir: Path, top_k: int):
    """Calcula e salva feature importance (gain, weight, cover)."""
    booster = model.get_booster()

    importance_types = ["gain", "weight", "cover"]
    all_importance = {}

    for imp_type in importance_types:
        scores = booster.get_score(importance_type=imp_type)
        mapped = {}
        for key, value in scores.items():
            idx = int(key.replace("f", ""))
            if idx < len(feat_cols):
                mapped[feat_cols[idx]] = value
        all_importance[imp_type] = mapped

    # Ranking por gain (mais informativo)
    gain_sorted = sorted(all_importance["gain"].items(), key=lambda x: x[1], reverse=True)

    # Salvar ranking completo
    ranking = []
    for rank, (feat, gain) in enumerate(gain_sorted, 1):
        ranking.append(
            {
                "rank": rank,
                "feature": feat,
                "gain": round(gain, 4),
                "weight": round(all_importance["weight"].get(feat, 0), 4),
                "cover": round(all_importance["cover"].get(feat, 0), 4),
            }
        )

    ranking_path = output_dir / "feature_importance_ranking.json"
    ranking_path.write_text(json.dumps(ranking, ensure_ascii=False, indent=2), encoding="utf-8")

    # Gráfico top-K
    top_features = gain_sorted[:top_k]
    names = [f[0] for f in top_features]
    values = [f[1] for f in top_features]

    fig, ax = plt.subplots(figsize=(12, 8))
    ax.barh(range(len(names)), values, color="steelblue")
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Gain")
    ax.set_title(f"Top {top_k} Features por Importância (Gain)")
    plt.tight_layout()
    fig.savefig(output_dir / "feature_importance_top_k.png", dpi=150)
    plt.close(fig)

    print(f"\n{'='*60}")
    print(f"Top {min(top_k, len(gain_sorted))} Features por Importância (Gain):")
    print(f"{'='*60}")
    for rank, (feat, gain) in enumerate(gain_sorted[:top_k], 1):
        print(f"  {rank:2d}. {feat:<55s} gain={gain:.2f}")

    return ranking, [r["feature"] for r in ranking]


def analyze_correlations(df, feat_cols, output_dir: Path, threshold: float = 0.95):
    """Analisa correlação entre features e identifica pares altamente correlacionados."""
    corr_matrix = df[feat_cols].corr()

    # Identificar pares com correlação > threshold
    high_corr_pairs = []
    for i in range(len(feat_cols)):
        for j in range(i + 1, len(feat_cols)):
            corr_val = abs(corr_matrix.iloc[i, j])
            if corr_val > threshold:
                high_corr_pairs.append(
                    {
                        "feature_1": feat_cols[i],
                        "feature_2": feat_cols[j],
                        "correlation": round(float(corr_val), 4),
                    }
                )

    high_corr_pairs.sort(key=lambda x: x["correlation"], reverse=True)

    corr_path = output_dir / "high_correlation_pairs.json"
    corr_path.write_text(json.dumps(high_corr_pairs, ensure_ascii=False, indent=2), encoding="utf-8")

    # Heatmap de correlação
    fig, ax = plt.subplots(figsize=(20, 16))
    sns.heatmap(corr_matrix, cmap="RdBu_r", center=0, ax=ax, xticklabels=False, yticklabels=False)
    ax.set_title("Matriz de Correlação — Features Geométricas")
    plt.tight_layout()
    fig.savefig(output_dir / "correlation_heatmap.png", dpi=150)
    plt.close(fig)

    # Features a remover (manter a de maior importância de cada par)
    to_remove = set()
    for pair in high_corr_pairs:
        to_remove.add(pair["feature_2"])  # remove a segunda do par

    print(f"\nPares com correlação > {threshold}: {len(high_corr_pairs)}")
    print(f"Features candidatas a remoção: {len(to_remove)}")

    return high_corr_pairs, to_remove


def analyze_test_errors(model, label_encoder, imputer, feat_cols, test_df, output_dir: Path):
    """Analisa erros no conjunto de teste e gera relatório detalhado."""
    if test_df.empty:
        print("Test set vazio, pulando análise de erros.")
        return None

    x_test = imputer.transform(test_df[feat_cols])
    y_test = label_encoder.transform(test_df["class_name"])

    pred = model.predict(x_test)
    proba = model.predict_proba(x_test)
    max_proba = proba.max(axis=1)

    classes = label_encoder.classes_

    # Classification report
    report_dict = classification_report(y_test, pred, target_names=[str(c) for c in classes], output_dict=True)
    report_path = output_dir / "test_classification_report.json"
    report_path.write_text(json.dumps(report_dict, ensure_ascii=False, indent=2), encoding="utf-8")

    # Confusion matrix
    cm = confusion_matrix(y_test, pred)
    fig, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=classes,
        yticklabels=classes,
        ax=ax,
    )
    ax.set_xlabel("Predito")
    ax.set_ylabel("Real")
    ax.set_title("Confusion Matrix — Teste")
    plt.xticks(rotation=45, ha="right", fontsize=7)
    plt.yticks(fontsize=7)
    plt.tight_layout()
    fig.savefig(output_dir / "confusion_matrix_test.png", dpi=150)
    plt.close(fig)

    # Erros detalhados
    errors = []
    for i in range(len(test_df)):
        if pred[i] != y_test[i]:
            row = test_df.iloc[i]
            errors.append(
                {
                    "image_path": row.get("image_path", ""),
                    "true_class": str(classes[y_test[i]]),
                    "predicted_class": str(classes[pred[i]]),
                    "confidence": round(float(max_proba[i]), 4),
                }
            )

    errors_path = output_dir / "test_errors.json"
    errors_path.write_text(json.dumps(errors, ensure_ascii=False, indent=2), encoding="utf-8")

    accuracy = float(np.mean(pred == y_test))
    print(f"\nTest Accuracy: {accuracy:.4f}")
    print(f"Erros: {len(errors)} / {len(test_df)}")

    # Classes mais confundidas
    confusion_pairs = {}
    for err in errors:
        pair_key = f"{err['true_class']} → {err['predicted_class']}"
        confusion_pairs[pair_key] = confusion_pairs.get(pair_key, 0) + 1

    sorted_pairs = sorted(confusion_pairs.items(), key=lambda x: x[1], reverse=True)
    print("\nPares mais confundidos:")
    for pair, count in sorted_pairs[:10]:
        print(f"  {pair}: {count}x")

    return errors


def launch_fiftyone_session(test_df, model, label_encoder, imputer, feat_cols):
    """Cria dataset FiftyOne com predições e erros para exploração visual."""
    try:
        import fiftyone as fo
    except ImportError:
        print("\nFiftyOne não instalado. Execute: pip install fiftyone")
        print("Pulando sessão FiftyOne.")
        return

    if test_df.empty:
        print("Test set vazio, pulando FiftyOne.")
        return

    x_test = imputer.transform(test_df[feat_cols])
    y_test = label_encoder.transform(test_df["class_name"])
    pred = model.predict(x_test)
    proba = model.predict_proba(x_test)
    max_proba = proba.max(axis=1)
    classes = label_encoder.classes_

    dataset = fo.Dataset(name="xgboost_cow_analysis", overwrite=True)

    samples = []
    for i in range(len(test_df)):
        row = test_df.iloc[i]
        image_path = row.get("image_path", "")

        if not image_path or not Path(image_path).exists():
            continue

        sample = fo.Sample(filepath=image_path)
        sample["ground_truth"] = fo.Classification(label=str(classes[y_test[i]]))
        sample["prediction"] = fo.Classification(
            label=str(classes[pred[i]]),
            confidence=float(max_proba[i]),
        )
        sample["correct"] = bool(pred[i] == y_test[i])
        sample["confidence"] = float(max_proba[i])
        samples.append(sample)

    if samples:
        dataset.add_samples(samples)
        print(f"\nDataset FiftyOne criado com {len(samples)} amostras.")

        session = fo.launch_app(dataset)
        print("Sessão FiftyOne lançada. Pressione Ctrl+C para sair.")
        session.wait()
    else:
        print("Nenhuma imagem válida encontrada para FiftyOne.")


def main():
    args = parse_args()
    features_csv = Path(args.features_csv)
    models_dir = Path(args.models_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not features_csv.exists():
        raise FileNotFoundError(f"CSV não encontrado: {features_csv}")
    if not models_dir.exists():
        raise FileNotFoundError(f"Diretório do modelo não encontrado: {models_dir}")

    print("Carregando artefatos...")
    model, label_encoder, imputer, feat_cols = load_artifacts(models_dir)

    print("Carregando dataset...")
    df = pd.read_csv(features_csv)
    test_df = df[df["split"] == "test"].copy()
    train_df = df[df["split"] == "train"].copy()
    all_feat_cols = feature_columns_from_df(df)

    print(f"Total features: {len(all_feat_cols)}")
    print(f"Features do modelo: {len(feat_cols)}")
    print(f"Train: {len(train_df)}, Test: {len(test_df)}")

    # 1. Feature importance
    print("\n" + "=" * 60)
    print("ANÁLISE DE FEATURE IMPORTANCE")
    print("=" * 60)
    ranking, ranked_features = analyze_feature_importance(model, feat_cols, output_dir, args.top_k)

    # 2. Correlações
    print("\n" + "=" * 60)
    print("ANÁLISE DE CORRELAÇÃO")
    print("=" * 60)
    high_corr_pairs, features_to_remove = analyze_correlations(df, all_feat_cols, output_dir)

    # 3. Erros no teste
    print("\n" + "=" * 60)
    print("ANÁLISE DE ERROS NO TESTE")
    print("=" * 60)
    errors = analyze_test_errors(model, label_encoder, imputer, feat_cols, test_df, output_dir)

    # 4. Recomendação de features
    recommended = [f for f in ranked_features[:args.top_k] if f not in features_to_remove]
    rec_path = output_dir / "recommended_features.json"
    rec_path.write_text(
        json.dumps({"recommended_features": recommended, "count": len(recommended)}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\nFeatures recomendadas (top-{args.top_k} sem correlação alta): {len(recommended)}")

    # 5. FiftyOne
    if args.launch_fiftyone:
        launch_fiftyone_session(test_df, model, label_encoder, imputer, feat_cols)

    print(f"\nRelatórios salvos em: {output_dir}")


if __name__ == "__main__":
    main()
