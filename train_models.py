"""Reproducible training and held-out evaluation pipeline for PHISHGUARD.

Trains Decision Tree, Random Forest, and XGBoost on the shared 22 URL-only
features after URL deduplication and explicit label mapping, evaluates on a
stratified 80:20 held-out test set, and saves models, metadata, metrics, and
evaluation plots under ``outputs/``.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from matplotlib import pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from phishguard.data import (
    LABEL_LEGITIMATE,
    LABEL_NAMES,
    LABEL_PHISHING,
    VALID_LABEL_CONVENTIONS,
    load_url_dataset,
)
from phishguard.features import FEATURE_NAMES, extract_features_batch
from phishguard.modeling import HybridURLClassifier

matplotlib.use("Agg")


def _build_models(random_state: int) -> dict[str, dict[str, Any]]:
    """Construct the three classifiers combining 22 URL features with char n-grams."""
    return {
        "decision_tree": {
            "display_name": "Decision Tree",
            "estimator": HybridURLClassifier(
                DecisionTreeClassifier(
                    max_depth=18,
                    min_samples_split=4,
                    class_weight="balanced",
                    random_state=random_state,
                )
            ),
            "hyperparameters": {
                "max_depth": 18,
                "min_samples_split": 4,
                "class_weight": "balanced",
                "tfidf_char_wb_ngrams": "3-5 (max_features=600)",
                "hard_https_root_phish_weight": 12.0,
                "random_state": random_state,
            },
        },
        "random_forest": {
            "display_name": "Random Forest",
            "estimator": HybridURLClassifier(
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=28,
                    class_weight="balanced_subsample",
                    n_jobs=-1,
                    random_state=random_state,
                )
            ),
            "hyperparameters": {
                "n_estimators": 200,
                "max_depth": 28,
                "class_weight": "balanced_subsample",
                "tfidf_char_wb_ngrams": "3-5 (max_features=600)",
                "hard_https_root_phish_weight": 12.0,
                "n_jobs": -1,
                "random_state": random_state,
            },
        },
        "xgboost": {
            "display_name": "XGBoost",
            "estimator": HybridURLClassifier(
                XGBClassifier(
                    n_estimators=300,
                    max_depth=6,
                    learning_rate=0.05,
                    subsample=0.9,
                    colsample_bytree=0.9,
                    objective="binary:logistic",
                    eval_metric="logloss",
                    n_jobs=-1,
                    random_state=random_state,
                )
            ),
            "hyperparameters": {
                "n_estimators": 300,
                "max_depth": 6,
                "learning_rate": 0.05,
                "subsample": 0.9,
                "colsample_bytree": 0.9,
                "tfidf_char_wb_ngrams": "3-5 (max_features=600)",
                "hard_https_root_phish_weight": 12.0,
                "objective": "binary:logistic",
                "eval_metric": "logloss",
                "n_jobs": -1,
                "random_state": random_state,
            },
        },
    }


def _evaluate_predictions(
    display_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> dict[str, Any]:
    """Compute held-out classification metrics and confusion-matrix counts."""
    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[LABEL_LEGITIMATE, LABEL_PHISHING]
    ).ravel()

    tn_i, fp_i, fn_i, tp_i = int(tn), int(fp), int(fn), int(tp)
    fpr = float(fp_i / (fp_i + tn_i)) if (fp_i + tn_i) > 0 else 0.0

    return {
        "Model": display_name,
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Precision": float(
            precision_score(y_true, y_pred, pos_label=LABEL_PHISHING, zero_division=0)
        ),
        "Recall": float(
            recall_score(y_true, y_pred, pos_label=LABEL_PHISHING, zero_division=0)
        ),
        "F1-score": float(
            f1_score(y_true, y_pred, pos_label=LABEL_PHISHING, zero_division=0)
        ),
        "False Positive Rate": fpr,
        "ROC-AUC": float(roc_auc_score(y_true, y_prob)),
        "TN": tn_i,
        "FP": fp_i,
        "FN": fn_i,
        "TP": tp_i,
    }


def _plot_confusion_matrix(
    cm_values: np.ndarray, display_name: str, out_path: Path
) -> None:
    """Render and save a 2x2 confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm_values, interpolation="nearest", cmap="viridis")
    fig.colorbar(im, ax=ax)

    labels = ["Legitimate", "Phishing"]
    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=labels,
        yticklabels=labels,
        xlabel="Predicted label",
        ylabel="True label",
        title=f"Confusion Matrix - {display_name}",
    )

    threshold = cm_values.max() / 2.0
    for row in range(2):
        for col in range(2):
            value = int(cm_values[row, col])
            color = "black" if value > threshold else "white"
            ax.text(col, row, f"{value}", ha="center", va="center", color=color)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_performance_comparison(results: list[dict[str, Any]], out_path: Path) -> None:
    """Render grouped bar chart for Accuracy, Precision, Recall, and F1-score."""
    metrics = ["Accuracy", "Precision", "Recall", "F1-score"]
    models = [row["Model"] for row in results]
    x = np.arange(len(models))
    width = 0.18

    fig, ax = plt.subplots(figsize=(9, 5))
    for idx, metric in enumerate(metrics):
        values = [row[metric] for row in results]
        offset = (idx - 1.5) * width
        ax.bar(x + offset, values, width=width, label=metric)

    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Score")
    ax.set_xlabel("Model")
    ax.set_title("Comparison of Classification Performance")
    ax.legend(loc="lower right")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_false_positive_rate(results: list[dict[str, Any]], out_path: Path) -> None:
    """Render false-positive rate (%) comparison bar chart."""
    models = [row["Model"] for row in results]
    fpr_pct = [row["False Positive Rate"] * 100.0 for row in results]

    fig, ax = plt.subplots(figsize=(8, 4.8))
    bars = ax.bar(models, fpr_pct, width=0.5)
    max_val = max(fpr_pct) if fpr_pct else 0.1
    ax.set_ylim(0.0, max(max_val * 1.25, 0.05))
    ax.set_ylabel("False-positive rate (%)")
    ax.set_xlabel("Machine learning classifier")
    ax.set_title("False-Positive Rate Comparison")
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    for bar, val in zip(bars, fpr_pct):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height(),
            f"{val:.4f}%",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_feature_importance(
    importances: np.ndarray, display_name: str, out_path: Path, top_k: int = 15
) -> None:
    """Render horizontal bar chart for top-k feature importances."""
    order = np.argsort(importances)[-top_k:]
    sorted_names = [FEATURE_NAMES[idx] for idx in order]
    sorted_vals = importances[order]

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    ax.barh(sorted_names, sorted_vals)
    ax.set_xlabel("Importance")
    ax.set_title(f"Top Feature Importances - {display_name}")
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_training_pipeline(
    data_path: str | Path,
    url_column: str = "URL",
    label_column: str = "label",
    numeric_label_convention: str = "one-is-phishing",
    output_dir: str | Path = "outputs",
    test_size: float = 0.20,
    random_state: int = 42,
) -> list[dict[str, Any]]:
    """Run end-to-end training, evaluation, and artifact generation."""
    if not (0.0 < test_size < 1.0):
        raise ValueError(f"test_size must be between 0 and 1, got {test_size}")

    dataset = load_url_dataset(
        csv_path=data_path,
        url_column=url_column,
        label_column=label_column,
        numeric_label_convention=numeric_label_convention,  # type: ignore[arg-type]
    )

    X = np.asarray(extract_features_batch(dataset.urls), dtype=np.float32)
    y = np.asarray(dataset.labels, dtype=np.int64)
    indices = np.arange(len(y))

    tr_idx, te_idx = train_test_split(
        indices,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    X_train, X_test = X[tr_idx], X[te_idx]
    y_train, y_test = y[tr_idx], y[te_idx]
    urls_train = [dataset.urls[i] for i in tr_idx]
    urls_test = [dataset.urls[i] for i in te_idx]

    out_root = Path(output_dir)
    models_dir = out_root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    model_specs = _build_models(random_state=random_state)
    results: list[dict[str, Any]] = []
    model_metadata: dict[str, Any] = {}

    for model_key, spec in model_specs.items():
        estimator = spec["estimator"]
        display_name = spec["display_name"]

        # Fit strictly on training subset only.
        estimator.fit(X_train, y_train, urls=urls_train)

        y_pred = estimator.predict_from_inputs(X_test, urls_test)
        y_prob = estimator.predict_proba_from_inputs(X_test, urls_test)[:, LABEL_PHISHING]

        metrics = _evaluate_predictions(
            display_name=display_name,
            y_true=y_test,
            y_pred=y_pred,
            y_prob=y_prob,
        )
        results.append(metrics)

        model_path = models_dir / f"{model_key}.joblib"
        joblib.dump(estimator, model_path, compress=3)

        model_metadata[model_key] = {
            "display_name": display_name,
            "file": model_path.name,
            "hyperparameters": spec["hyperparameters"],
        }

        cm_array = np.array(
            [[metrics["TN"], metrics["FP"]], [metrics["FN"], metrics["TP"]]],
            dtype=np.int64,
        )
        _plot_confusion_matrix(
            cm_array,
            display_name=display_name,
            out_path=out_root / f"confusion_matrix_{model_key}.png",
        )

        if model_key in {"random_forest", "xgboost"} and hasattr(
            estimator, "feature_importances_"
        ):
            _plot_feature_importance(
                np.asarray(estimator.feature_importances_, dtype=np.float64),
                display_name=display_name,
                out_path=out_root / f"feature_importance_{model_key}.png",
            )

    _plot_performance_comparison(results, out_root / "performance_comparison.png")
    _plot_false_positive_rate(results, out_root / "false_positive_rate.png")

    csv_fields = [
        "Model",
        "Accuracy",
        "Precision",
        "Recall",
        "F1-score",
        "False Positive Rate",
        "ROC-AUC",
        "TN",
        "FP",
        "FN",
        "TP",
    ]
    comparison_csv_path = out_root / "model_comparison.csv"
    with comparison_csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=csv_fields)
        writer.writeheader()
        writer.writerows(results)

    comparison_json_path = out_root / "model_comparison.json"
    comparison_json_path.write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )

    metadata = {
        "feature_names": list(FEATURE_NAMES),
        "feature_count": len(FEATURE_NAMES),
        "label_mapping": {str(k): v for k, v in LABEL_NAMES.items()},
        "positive_class": LABEL_PHISHING,
        "negative_class": LABEL_LEGITIMATE,
        "numeric_label_convention": numeric_label_convention,
        "split": {
            "test_size": test_size,
            "random_state": random_state,
            "stratify": True,
            "train_rows": int(len(y_train)),
            "test_rows": int(len(y_test)),
            "train_legitimate": int(np.sum(y_train == LABEL_LEGITIMATE)),
            "train_phishing": int(np.sum(y_train == LABEL_PHISHING)),
            "test_legitimate": int(np.sum(y_test == LABEL_LEGITIMATE)),
            "test_phishing": int(np.sum(y_test == LABEL_PHISHING)),
        },
        "dataset_summary": asdict(dataset.summary),
        "models": model_metadata,
        "package_versions": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
            "matplotlib": matplotlib.__version__,
            "joblib": joblib.__version__,
        },
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (models_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    return results


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate Decision Tree, Random Forest, and XGBoost on 22 URL-only features."
    )
    parser.add_argument(
        "--data",
        default="PhiUSIIL_Phishing_URL_Dataset.csv",
        help="Path to the labelled CSV dataset.",
    )
    parser.add_argument(
        "--url-column",
        default="URL",
        help="Name of the raw URL column in the CSV.",
    )
    parser.add_argument(
        "--label-column",
        default="label",
        help="Name of the binary label column in the CSV.",
    )
    parser.add_argument(
        "--numeric-label-convention",
        choices=list(VALID_LABEL_CONVENTIONS),
        default="one-is-phishing",
        help="Source dataset numeric label convention (use 'one-is-legitimate' for PhiUSIIL).",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs",
        help="Directory where models, metrics, metadata, and plots are saved.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.20,
        help="Proportion of deduplicated dataset reserved for held-out testing.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for stratified split and classifiers.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    results = run_training_pipeline(
        data_path=args.data,
        url_column=args.url_column,
        label_column=args.label_column,
        numeric_label_convention=args.numeric_label_convention,
        output_dir=args.output_dir,
        test_size=args.test_size,
        random_state=args.random_state,
    )
    for row in results:
        print(
            f"{row['Model']}: Acc={row['Accuracy']:.6f}, "
            f"Prec={row['Precision']:.6f}, Rec={row['Recall']:.6f}, "
            f"F1={row['F1-score']:.6f}, FPR={row['False Positive Rate']:.6f}, "
            f"AUC={row['ROC-AUC']:.6f} "
            f"(TN={row['TN']}, FP={row['FP']}, FN={row['FN']}, TP={row['TP']})"
        )


if __name__ == "__main__":
    main()
