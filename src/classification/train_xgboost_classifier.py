import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.preprocessing import LabelEncoder


def parse_args():
    parser = argparse.ArgumentParser(description="Treina XGBoost com features geométricas para 30 classes.")
    parser.add_argument(
        "--features-csv",
        default="data/datasets/classifications/geometric_features.csv",
        help="CSV com features geométricas e colunas class_name/split.",
    )
    parser.add_argument("--models-dir", default="models/xgboost", help="Diretório de saída dos artefatos do modelo.")
    parser.add_argument(
        "--unknown-threshold",
        type=float,
        default=-1.0,
        help="Limiar fixo de confiança para classe desconhecida. Se <0, calibra no split val.",
    )
    parser.add_argument(
        "--top-k-features",
        type=int,
        default=0,
        help="Número de top features a usar (0 = seleção automática por importância).",
    )
    parser.add_argument(
        "--correlation-threshold",
        type=float,
        default=0.95,
        help="Limiar de correlação para remoção de features redundantes.",
    )
    return parser.parse_args()


def split_dataset(df: pd.DataFrame):
    if "split" not in df.columns:
        raise ValueError("CSV de features precisa da coluna 'split' com train/val/test.")

    train_df = df[df["split"] == "train"].copy()
    val_df = df[df["split"] == "val"].copy()
    test_df = df[df["split"] == "test"].copy()

    if train_df.empty:
        raise ValueError("Split train vazio no CSV de features.")

    return train_df, val_df, test_df


def feature_columns(df: pd.DataFrame):
    excluded = {"image_path", "payload_path", "class_name", "cow_id", "fold", "split"}
    candidates = [col for col in df.columns if col not in excluded]
    numeric_candidates = [col for col in candidates if pd.api.types.is_numeric_dtype(df[col])]
    if not numeric_candidates:
        raise ValueError("Nenhuma coluna numérica de feature encontrada no CSV.")
    return numeric_candidates


def remove_correlated_features(df: pd.DataFrame, feat_cols: list[str], threshold: float = 0.95) -> list[str]:
    """Remove features com correlação acima do threshold, mantendo a primeira de cada par."""
    if threshold >= 1.0:
        return feat_cols

    corr_matrix = df[feat_cols].corr().abs()
    upper_tri = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))

    to_drop = set()
    for col in upper_tri.columns:
        high_corr = upper_tri.index[upper_tri[col] > threshold].tolist()
        for corr_feat in high_corr:
            to_drop.add(corr_feat)

    remaining = [c for c in feat_cols if c not in to_drop]
    if to_drop:
        print(f"  Removidas {len(to_drop)} features com correlação > {threshold}")
        print(f"  Features restantes: {len(remaining)}/{len(feat_cols)}")

    return remaining


def select_top_features(
    model: xgb.XGBClassifier,
    feat_cols: list[str],
    top_k: int = 0,
) -> list[str]:
    """Seleciona top-K features por importância (gain). Se top_k=0, usa heurística automática."""
    booster = model.get_booster()
    scores = booster.get_score(importance_type="gain")

    feat_importance = {}
    for key, value in scores.items():
        idx = int(key.replace("f", ""))
        if idx < len(feat_cols):
            feat_importance[feat_cols[idx]] = value

    sorted_features = sorted(feat_importance.items(), key=lambda x: x[1], reverse=True)

    if top_k <= 0:
        # Heurística: manter features com importância > 5% da máxima
        if not sorted_features:
            return feat_cols
        max_gain = sorted_features[0][1]
        threshold = max_gain * 0.05
        selected = [f for f, g in sorted_features if g >= threshold]
        # Garantir mínimo de 15 features
        if len(selected) < 15 and len(sorted_features) >= 15:
            selected = [f for f, _ in sorted_features[:15]]
        elif len(selected) < 15:
            selected = [f for f, _ in sorted_features]
    else:
        selected = [f for f, _ in sorted_features[:top_k]]

    return selected


def evaluate(model, label_encoder, imputer, feature_cols, eval_df: pd.DataFrame):
    if eval_df.empty:
        return None

    x_eval = imputer.transform(eval_df[feature_cols])
    y_eval = label_encoder.transform(eval_df["class_name"])

    pred = model.predict(x_eval)
    proba = model.predict_proba(x_eval)
    max_proba = proba.max(axis=1)

    classes = label_encoder.classes_
    report = classification_report(y_eval, pred, target_names=[str(c) for c in classes], output_dict=True)
    cm = confusion_matrix(y_eval, pred).tolist()

    return {
        "samples": int(len(eval_df)),
        "accuracy": float(accuracy_score(y_eval, pred)),
        "f1_macro": float(f1_score(y_eval, pred, average="macro")),
        "max_proba_mean": float(np.mean(max_proba)),
        "max_proba_p10": float(np.percentile(max_proba, 10)),
        "per_class_report": report,
        "confusion_matrix": cm,
    }


def calibrate_threshold(model, label_encoder, imputer, feature_cols, val_df: pd.DataFrame, fixed_threshold: float):
    if fixed_threshold >= 0:
        return float(fixed_threshold)

    if val_df.empty:
        return 0.55

    x_val = imputer.transform(val_df[feature_cols])
    y_val = label_encoder.transform(val_df["class_name"])

    pred = model.predict(x_val)
    proba = model.predict_proba(x_val)
    max_proba = proba.max(axis=1)

    correct_mask = pred == y_val
    correct_scores = max_proba[correct_mask]

    if len(correct_scores) == 0:
        return 0.55

    threshold = float(np.percentile(correct_scores, 10))
    return float(min(0.95, max(0.35, threshold)))


def main():
    args = parse_args()
    features_csv = Path(args.features_csv)
    models_dir = Path(args.models_dir)

    if not features_csv.exists():
        raise FileNotFoundError(f"Arquivo de features não encontrado: {features_csv}")

    models_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(features_csv)
    if "class_name" not in df.columns:
        raise ValueError("CSV de features precisa da coluna 'class_name'.")

    train_df, val_df, test_df = split_dataset(df)
    feat_cols = feature_columns(df)

    print(f"Features originais: {len(feat_cols)}")

    # --- Remoção de features altamente correlacionadas ---
    feat_cols = remove_correlated_features(train_df, feat_cols, threshold=args.correlation_threshold)

    # --- Preparação dos dados ---
    x_train = train_df[feat_cols]
    y_train_raw = train_df["class_name"]

    imputer = SimpleImputer(strategy="median")
    x_train_imp = imputer.fit_transform(x_train)

    label_encoder = LabelEncoder()
    y_train = label_encoder.fit_transform(y_train_raw)

    # --- Treino inicial (para seleção de features) ---
    print("\nFase 1: Treino inicial para seleção de features...")
    initial_model = xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=len(label_encoder.classes_),
        n_estimators=200,
        max_depth=4,
        learning_rate=0.1,
        subsample=0.7,
        colsample_bytree=0.7,
        min_child_weight=5,
        reg_alpha=0.5,
        reg_lambda=2.0,
        gamma=0.3,
        eval_metric="mlogloss",
        random_state=42,
    )
    initial_model.fit(x_train_imp, y_train)

    # --- Seleção de features ---
    selected_features = select_top_features(initial_model, feat_cols, top_k=args.top_k_features)
    print(f"\nFeatures selecionadas: {len(selected_features)}/{len(feat_cols)}")
    for i, feat in enumerate(selected_features, 1):
        print(f"  {i:2d}. {feat}")

    # --- Re-preparar dados com features selecionadas ---
    feat_cols = selected_features

    x_train = train_df[feat_cols]
    imputer = SimpleImputer(strategy="median")
    x_train_imp = imputer.fit_transform(x_train)

    # Preparar eval_set para early stopping
    eval_sets = [(x_train_imp, y_train)]
    if not val_df.empty:
        x_val_imp = imputer.transform(val_df[feat_cols])
        y_val = label_encoder.transform(val_df["class_name"])
        eval_sets.append((x_val_imp, y_val))

    # --- Treino final com early stopping ---
    print("\nFase 2: Treino final com features selecionadas e early stopping...")
    model = xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=len(label_encoder.classes_),
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.7,
        colsample_bytree=0.7,
        min_child_weight=5,
        reg_alpha=0.5,
        reg_lambda=2.0,
        gamma=0.3,
        eval_metric="mlogloss",
        early_stopping_rounds=30,
        random_state=42,
    )
    model.fit(
        x_train_imp,
        y_train,
        eval_set=eval_sets,
        verbose=10,
    )

    best_iteration = model.best_iteration if hasattr(model, "best_iteration") else model.n_estimators
    print(f"\nMelhor iteração: {best_iteration}")

    # --- Calibrar threshold ---
    threshold = calibrate_threshold(model, label_encoder, imputer, feat_cols, val_df, args.unknown_threshold)

    # --- Avaliar ---
    train_metrics = evaluate(model, label_encoder, imputer, feat_cols, train_df)
    val_metrics = evaluate(model, label_encoder, imputer, feat_cols, val_df)
    test_metrics = evaluate(model, label_encoder, imputer, feat_cols, test_df)

    # --- Salvar artefatos ---
    def save_artifacts(target_dir: Path) -> None:
        target_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, target_dir / "xgboost_cow_id.pkl")
        joblib.dump(label_encoder, target_dir / "xgb_label_encoder.pkl")
        joblib.dump(imputer, target_dir / "xgb_imputer.pkl")

        (target_dir / "xgb_feature_columns.json").write_text(
            json.dumps({"feature_columns": feat_cols}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        (target_dir / "xgb_unknown_threshold.json").write_text(
            json.dumps({"unknown_threshold": threshold}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    save_artifacts(models_dir)

    # --- Feature importance final ---
    booster = model.get_booster()
    gain_scores = booster.get_score(importance_type="gain")
    feature_importance = []
    for key, value in sorted(gain_scores.items(), key=lambda x: x[1], reverse=True):
        idx = int(key.replace("f", ""))
        if idx < len(feat_cols):
            feature_importance.append({"feature": feat_cols[idx], "gain": round(value, 4)})

    # --- Relatório ---
    report = {
        "features_csv": str(features_csv.resolve()),
        "num_classes": int(len(label_encoder.classes_)),
        "classes": label_encoder.classes_.tolist(),
        "unknown_threshold": threshold,
        "best_iteration": best_iteration,
        "features_used": len(feat_cols),
        "features_total_original": len(feature_columns(df)),
        "feature_importance": feature_importance,
        "train_metrics": train_metrics,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "artifacts": {
            "model": str((models_dir / "xgboost_cow_id.pkl").resolve()),
            "label_encoder": str((models_dir / "xgb_label_encoder.pkl").resolve()),
            "imputer": str((models_dir / "xgb_imputer.pkl").resolve()),
            "feature_columns": str((models_dir / "xgb_feature_columns.json").resolve()),
            "threshold": str((models_dir / "xgb_unknown_threshold.json").resolve()),
        },
    }

    report_path = models_dir / "xgb_training_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=" * 70)
    print("Treino XGBoost concluído")
    print(f"- classes: {report['num_classes']}")
    print(f"- features usadas: {report['features_used']}/{report['features_total_original']}")
    print(f"- melhor iteração: {best_iteration}")
    print(f"- limiar desconhecida: {threshold:.4f}")
    if train_metrics:
        print(f"- train accuracy: {train_metrics['accuracy']:.4f}")
    if val_metrics:
        print(f"- val accuracy:   {val_metrics['accuracy']:.4f}")
    if test_metrics:
        print(f"- test accuracy:  {test_metrics['accuracy']:.4f}")
        print(f"- test f1_macro:  {test_metrics['f1_macro']:.4f}")
    print(f"- relatório: {report_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
