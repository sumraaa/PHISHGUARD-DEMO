"""Flask web interface for PHISHGUARD URL-only phishing detection.

Analyzes submitted URL strings strictly via lexical/structural feature
extraction; never fetches, resolves, or opens submitted URLs.
"""

from __future__ import annotations

import csv
import json
import secrets
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from flask import (
    Flask,
    jsonify,
    redirect,
    render_template,
    request,
    send_from_directory,
    session,
    url_for,
)

from phishguard.features import FEATURE_NAMES, extract_url_features

MAX_URL_LENGTH = 4096
SAFETY_DISCLAIMER = (
    "Predictions and class probabilities are uncalibrated classifier estimates "
    "based solely on URL text features—not a definitive risk score. PHISHGUARD "
    "never visits, resolves, or inspects live websites, so a 'Legitimate' "
    "prediction is not a guarantee of safety."
)


@dataclass
class LoadedArtifacts:
    """Container for loaded classifier models, metadata, and load diagnostics."""

    models: dict[str, Any]
    model_labels: dict[str, str]
    feature_names: list[str]
    label_mapping: dict[int, str]
    positive_class: int
    negative_class: int
    load_errors: list[str]
    dataset_context: dict[str, Any]

    @property
    def is_ready(self) -> bool:
        return len(self.models) > 0 and len(self.feature_names) == len(FEATURE_NAMES)


ALLOWED_OUTPUT_PLOTS: frozenset[str] = frozenset(
    {
        "confusion_matrix_decision_tree.png",
        "confusion_matrix_random_forest.png",
        "confusion_matrix_xgboost.png",
        "performance_comparison.png",
        "false_positive_rate.png",
        "feature_importance_random_forest.png",
        "feature_importance_xgboost.png",
    }
)


def _extract_top_feature_importances(
    artifacts: LoadedArtifacts, top_k: int = 8
) -> dict[str, list[dict[str, Any]]]:
    """Read feature importances directly from loaded Random Forest / XGBoost models."""
    importances_by_model: dict[str, list[dict[str, Any]]] = {}
    if not artifacts.feature_names:
        return importances_by_model

    for key in ("random_forest", "xgboost"):
        estimator = artifacts.models.get(key)
        if estimator is None or not hasattr(estimator, "feature_importances_"):
            continue
        raw_vals = estimator.feature_importances_
        if len(raw_vals) != len(artifacts.feature_names):
            continue
        pairs = sorted(
            zip(artifacts.feature_names, (float(v) for v in raw_vals)),
            key=lambda item: item[1],
            reverse=True,
        )[:top_k]
        max_val = pairs[0][1] if pairs and pairs[0][1] > 0 else 1.0
        importances_by_model[key] = [
            {
                "name": name,
                "importance": val,
                "bar_pct": round((val / max_val) * 100.0, 2),
            }
            for name, val in pairs
        ]
    return importances_by_model


def _load_comparison_rows(root: Path) -> tuple[list[dict[str, Any]], str | None]:
    """Load comparison metrics from model_comparison.json with CSV fallback."""
    comparison_json = root / "model_comparison.json"
    if comparison_json.is_file():
        try:
            loaded = json.loads(comparison_json.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                return loaded, "model_comparison.json"
        except (OSError, json.JSONDecodeError):
            pass

    comparison_csv = root / "model_comparison.csv"
    if comparison_csv.is_file():
        try:
            rows: list[dict[str, Any]] = []
            with comparison_csv.open("r", encoding="utf-8-sig", newline="") as handle:
                for row in csv.DictReader(handle):
                    rows.append(
                        {
                            "Model": row["Model"],
                            "Accuracy": float(row["Accuracy"]),
                            "Precision": float(row["Precision"]),
                            "Recall": float(row["Recall"]),
                            "F1-score": float(row["F1-score"]),
                            "False Positive Rate": float(row["False Positive Rate"]),
                            "ROC-AUC": float(row["ROC-AUC"]),
                            "TN": int(row["TN"]),
                            "FP": int(row["FP"]),
                            "FN": int(row["FN"]),
                            "TP": int(row["TP"]),
                        }
                    )
            if rows:
                return rows, "model_comparison.csv"
        except (OSError, KeyError, ValueError):
            pass

    return [], None


def load_research_results(
    outputs_dir: str | Path, artifacts: LoadedArtifacts
) -> dict[str, Any]:
    """Load held-out evaluation metrics and plot availability from outputs/ only."""
    root = Path(outputs_dir)
    comparison_rows, source_file = _load_comparison_rows(root)

    available_plots = {
        name: (root / name).is_file() for name in sorted(ALLOWED_OUTPUT_PLOTS)
    }
    feature_importances = _extract_top_feature_importances(artifacts)

    summary_stats: dict[str, Any] = {}
    if comparison_rows:
        best_f1_row = max(comparison_rows, key=lambda r: float(r.get("F1-score", 0.0)))
        best_auc_row = max(comparison_rows, key=lambda r: float(r.get("ROC-AUC", 0.0)))
        lowest_fpr_row = min(
            comparison_rows, key=lambda r: float(r.get("False Positive Rate", 1.0))
        )
        max_fpr = max(float(r.get("False Positive Rate", 0.0)) for r in comparison_rows)
        summary_stats = {
            "best_f1_model": best_f1_row["Model"],
            "best_f1_pct": float(best_f1_row["F1-score"]) * 100.0,
            "best_auc_model": best_auc_row["Model"],
            "best_auc": float(best_auc_row["ROC-AUC"]),
            "lowest_fpr_model": lowest_fpr_row["Model"],
            "lowest_fpr_pct": float(lowest_fpr_row["False Positive Rate"]) * 100.0,
            "lowest_fpr_fp": int(lowest_fpr_row["FP"]),
            "lowest_fpr_legit": int(lowest_fpr_row["TN"]) + int(lowest_fpr_row["FP"]),
            "max_fpr_pct": max_fpr * 100.0 if max_fpr > 0 else 0.1,
            "misclassified_summary": " · ".join(
                f"{row['Model']}: {int(row['FP']) + int(row['FN']):,}"
                for row in comparison_rows
            ),
        }

    return {
        "has_comparison": len(comparison_rows) > 0,
        "source_file": source_file,
        "comparison_rows": comparison_rows,
        "dataset_context": artifacts.dataset_context,
        "available_plots": available_plots,
        "feature_importances": feature_importances,
        "model_labels": artifacts.model_labels,
        "summary_stats": summary_stats,
    }


def load_artifacts(models_dir: str | Path = "outputs/models") -> LoadedArtifacts:
    """Load saved models and metadata.json gracefully without crashing on missing files."""
    base_dir = Path(models_dir)
    metadata_path = base_dir / "metadata.json"
    load_errors: list[str] = []

    if not metadata_path.is_file():
        return LoadedArtifacts(
            models={},
            model_labels={},
            feature_names=[],
            label_mapping={0: "legitimate", 1: "phishing"},
            positive_class=1,
            negative_class=0,
            load_errors=[
                f"Model metadata not found at '{metadata_path}'. "
                "Run train_models.py to generate models and metadata."
            ],
            dataset_context={},
        )

    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return LoadedArtifacts(
            models={},
            model_labels={},
            feature_names=[],
            label_mapping={0: "legitimate", 1: "phishing"},
            positive_class=1,
            negative_class=0,
            load_errors=[f"Failed to read metadata.json: {exc}"],
            dataset_context={},
        )

    feature_names = metadata.get("feature_names", [])
    if list(feature_names) != list(FEATURE_NAMES):
        return LoadedArtifacts(
            models={},
            model_labels={},
            feature_names=[],
            label_mapping={0: "legitimate", 1: "phishing"},
            positive_class=1,
            negative_class=0,
            load_errors=[
                "Saved metadata feature_names do not match phishguard.features.FEATURE_NAMES."
            ],
            dataset_context={},
        )

    raw_label_map = metadata.get("label_mapping", {"0": "legitimate", "1": "phishing"})
    label_mapping = {int(k): str(v) for k, v in raw_label_map.items()}
    positive_class = int(metadata.get("positive_class", 1))
    negative_class = int(metadata.get("negative_class", 0))

    models: dict[str, Any] = {}
    model_labels: dict[str, str] = {}
    model_specs = metadata.get("models", {})

    for model_key, spec in model_specs.items():
        filename = spec.get("file", f"{model_key}.joblib")
        model_path = base_dir / filename
        display_name = str(spec.get("display_name", model_key))
        if not model_path.is_file():
            load_errors.append(f"Missing model file for {display_name}: '{model_path}'.")
            continue
        try:
            models[model_key] = joblib.load(model_path)
            model_labels[model_key] = display_name
        except Exception as exc:  # noqa: BLE001
            load_errors.append(f"Failed to load {display_name} ('{model_path}'): {exc}")

    if not models and not load_errors:
        load_errors.append("No trained models were listed in metadata.json.")

    dataset_summary = metadata.get("dataset_summary", {})
    split_info = metadata.get("split", {})
    dataset_context = {
        "source_path": dataset_summary.get("source_path", ""),
        "raw_rows": dataset_summary.get("raw_rows"),
        "clean_rows": dataset_summary.get("clean_rows"),
        "duplicate_urls_dropped": dataset_summary.get("duplicate_urls_dropped"),
        "ignored_columns_count": dataset_summary.get("ignored_columns_count"),
        "numeric_label_convention": metadata.get("numeric_label_convention", ""),
        "legitimate_count": dataset_summary.get("legitimate_count"),
        "phishing_count": dataset_summary.get("phishing_count"),
        "train_rows": split_info.get("train_rows"),
        "test_rows": split_info.get("test_rows"),
        "test_legitimate": split_info.get("test_legitimate"),
        "test_phishing": split_info.get("test_phishing"),
        "test_size": split_info.get("test_size"),
        "random_state": split_info.get("random_state"),
        "stratify": split_info.get("stratify"),
        "generated_at_utc": metadata.get("generated_at_utc", ""),
    }

    return LoadedArtifacts(
        models=models,
        model_labels=model_labels,
        feature_names=list(feature_names),
        label_mapping=label_mapping,
        positive_class=positive_class,
        negative_class=negative_class,
        load_errors=load_errors,
        dataset_context=dataset_context,
    )


def validate_url_input(raw_url: str | None) -> tuple[str | None, str | None]:
    """Validate submitted URL text without any network or DNS operations."""
    if raw_url is None:
        return None, "Please enter a URL string to analyze."

    cleaned = raw_url.strip()
    if not cleaned:
        return None, "Please enter a non-empty URL string."

    if len(cleaned) > MAX_URL_LENGTH:
        return None, f"URL exceeds maximum supported length of {MAX_URL_LENGTH} characters."

    if any(ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
        return None, "URL contains invalid control or newline characters."

    return cleaned, None


def build_explanation(feature_map: dict[str, int], predicted_label: str) -> list[str]:
    """Generate factual lexical/structural notes strictly from the 22 extracted features."""
    notes: list[str] = []

    if feature_map["has_https"] == 1:
        notes.append("Scheme is HTTPS (has_https = 1).")
    else:
        notes.append("Scheme is not HTTPS (has_https = 0).")

    if feature_map["has_ip_address"] == 1:
        notes.append("Host parses as an IP address (has_ip_address = 1).")

    if feature_map["has_url_shortener"] == 1:
        notes.append("Hostname matches a configured URL shortener (has_url_shortener = 1).")

    if feature_map["has_suspicious_keyword"] == 1:
        notes.append("Lowercased URL contains a configured keyword such as login, verify, secure, or account (has_suspicious_keyword = 1).")

    if feature_map["has_port"] == 1:
        notes.append("Explicit port number is present (has_port = 1).")

    if feature_map["has_ip_address"] == 0 and feature_map["subdomain_count"] > 0:
        notes.append(f"Subdomain levels beyond root domain: {feature_map['subdomain_count']}.")

    if feature_map["count_query_parameters"] > 0:
        notes.append(
            f"Query parameters: {feature_map['count_query_parameters']} "
            f"(query_length = {feature_map['query_length']})."
        )

    notes.append(
        f"Character counts: {feature_map['url_length']} total chars "
        f"(host {feature_map['hostname_length']}, path {feature_map['path_length']}), "
        f"{feature_map['count_dots']} dots, {feature_map['count_slash']} slashes, "
        f"{feature_map['count_digits']} digits, {feature_map['count_letters']} letters, "
        f"{feature_map['count_special_chars']} non-alphanumeric chars."
    )

    return notes


def _predict_url(
    artifacts: LoadedArtifacts, url: str, model_key: str
) -> dict[str, Any]:
    """Run feature extraction and model inference using training metadata order."""
    feature_map = extract_url_features(url)
    ordered_vector = [feature_map[name] for name in artifacts.feature_names]
    features_array = np.asarray([ordered_vector], dtype=np.float32)

    estimator = artifacts.models[model_key]
    probabilities: dict[str, float] | None = None
    if hasattr(estimator, "predict_proba"):
        probs = estimator.predict_proba(features_array)[0]
        classes = list(
            getattr(estimator, "classes_", [artifacts.negative_class, artifacts.positive_class])
        )
        prob_by_class = {int(cls): float(prob) for cls, prob in zip(classes, probs)}
        probabilities = {
            "legitimate": prob_by_class.get(artifacts.negative_class, 0.0),
            "phishing": prob_by_class.get(artifacts.positive_class, 0.0),
        }

    predicted_class = int(estimator.predict(features_array)[0])
    raw_label = artifacts.label_mapping.get(
        predicted_class, "phishing" if predicted_class == artifacts.positive_class else "legitimate"
    )
    prediction_title = raw_label.capitalize()

    return {
        "url": url,
        "model_key": model_key,
        "model_name": artifacts.model_labels[model_key],
        "predicted_class": predicted_class,
        "prediction": prediction_title,
        "is_phishing": predicted_class == artifacts.positive_class,
        "probabilities": probabilities,
        "explanation": build_explanation(feature_map, prediction_title),
        "features": feature_map,
        "disclaimer": SAFETY_DISCLAIMER,
    }


def create_app(
    models_dir: str | Path = "outputs/models",
    outputs_dir: str | Path | None = None,
) -> Flask:
    """Create and configure the PHISHGUARD Flask application."""
    app = Flask(__name__)
    app.secret_key = secrets.token_hex(32)
    resolved_models_dir = Path(models_dir)
    resolved_outputs_dir = (
        Path(outputs_dir) if outputs_dir is not None else resolved_models_dir.parent
    )
    artifacts = load_artifacts(models_dir=resolved_models_dir)
    research_results = load_research_results(resolved_outputs_dir, artifacts)
    app.config["ARTIFACTS"] = artifacts
    app.config["RESEARCH_RESULTS"] = research_results
    app.config["OUTPUTS_DIR"] = resolved_outputs_dir

    default_model_key = (
        "xgboost"
        if "xgboost" in artifacts.models
        else next(iter(artifacts.models), "")
    )

    @app.after_request
    def apply_security_headers(response: Any) -> Any:
        response.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'self'; script-src 'self'; style-src 'self'; "
            "img-src 'self'; font-src 'self'; connect-src 'self'; "
            "object-src 'none'; base-uri 'self'; form-action 'self'; "
            "frame-ancestors 'none'",
        )
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        return response

    @app.route("/", methods=["GET", "POST"])
    def index() -> tuple[str, int] | str:
        current_artifacts: LoadedArtifacts = app.config["ARTIFACTS"]
        submitted_url = ""
        selected_model = default_model_key
        error_message: str | None = None
        status_code = 200

        if request.method == "POST":
            submitted_url = request.form.get("url", "")
            selected_model = request.form.get("model", default_model_key)

            if not current_artifacts.is_ready:
                error_message = (
                    "No trained models are currently available. "
                    "Please run train_models.py first."
                )
                status_code = 503
            elif selected_model not in current_artifacts.models:
                error_message = f"Selected model '{selected_model}' is not available."
                status_code = 400
            else:
                cleaned_url, validation_error = validate_url_input(submitted_url)
                if validation_error or cleaned_url is None:
                    error_message = validation_error
                    status_code = 400
                else:
                    try:
                        result = _predict_url(
                            current_artifacts, cleaned_url, selected_model
                        )
                    except Exception:  # noqa: BLE001
                        error_message = (
                            "Prediction failed for the selected model. Please try again."
                        )
                        status_code = 500
                    else:
                        session["last_scan"] = {
                            "url": cleaned_url,
                            "model": selected_model,
                        }
                        return (
                            render_template(
                                "analysis.html",
                                active_page="analysis",
                                artifacts=current_artifacts,
                                result=result,
                                disclaimer=SAFETY_DISCLAIMER,
                            ),
                            200,
                        )

        return (
            render_template(
                "scanner.html",
                active_page="scanner",
                artifacts=current_artifacts,
                submitted_url=submitted_url,
                selected_model=selected_model,
                error_message=error_message,
                disclaimer=SAFETY_DISCLAIMER,
            ),
            status_code,
        )

    @app.get("/analysis")
    def analysis() -> Any:
        current_artifacts: LoadedArtifacts = app.config["ARTIFACTS"]
        saved = session.get("last_scan")
        if (
            not current_artifacts.is_ready
            or not isinstance(saved, dict)
            or not isinstance(saved.get("url"), str)
            or saved.get("model") not in current_artifacts.models
        ):
            return redirect(url_for("index"))

        try:
            result = _predict_url(current_artifacts, saved["url"], saved["model"])
        except Exception:  # noqa: BLE001
            return redirect(url_for("index"))

        return render_template(
            "analysis.html",
            active_page="analysis",
            artifacts=current_artifacts,
            result=result,
            disclaimer=SAFETY_DISCLAIMER,
        )

    @app.get("/research")
    def research() -> str:
        current_artifacts: LoadedArtifacts = app.config["ARTIFACTS"]
        current_research = load_research_results(
            app.config["OUTPUTS_DIR"], current_artifacts
        )
        return render_template(
            "research.html",
            active_page="research",
            artifacts=current_artifacts,
            research=current_research,
            disclaimer=SAFETY_DISCLAIMER,
        )

    @app.get("/dashboard")
    def dashboard() -> Any:
        return redirect(url_for("research"))

    @app.get("/different")
    def different() -> Any:
        return redirect(url_for("research") + "#method")

    @app.get("/reset")
    def reset_scan() -> Any:
        return redirect(url_for("index"))

    @app.get("/api/results")
    def api_results() -> tuple[Any, int]:
        """Return held-out evaluation metrics, confusion counts, and feature importances."""
        current_artifacts: LoadedArtifacts = app.config["ARTIFACTS"]
        results_payload = load_research_results(
            app.config["OUTPUTS_DIR"], current_artifacts
        )
        return jsonify(results_payload), 200

    @app.get("/outputs/<path:filename>")
    def output_plot(filename: str) -> tuple[Any, int] | Any:
        """Serve allowlisted generated evaluation PNGs from outputs/."""
        if filename not in ALLOWED_OUTPUT_PLOTS:
            return jsonify({"error": "Requested output artifact is not available."}), 404
        out_dir = Path(app.config["OUTPUTS_DIR"]).resolve()
        if not (out_dir / filename).is_file():
            return jsonify({"error": "Output plot has not been generated yet."}), 404
        return send_from_directory(out_dir, filename)

    @app.post("/api/predict")
    def api_predict() -> tuple[Any, int]:
        current_artifacts: LoadedArtifacts = app.config["ARTIFACTS"]
        if not current_artifacts.is_ready:
            return (
                jsonify(
                    {
                        "error": "Trained models are unavailable.",
                        "details": current_artifacts.load_errors,
                    }
                ),
                503,
            )

        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "Request body must be a JSON object."}), 400

        model_key = str(payload.get("model", default_model_key))
        if model_key not in current_artifacts.models:
            return (
                jsonify(
                    {
                        "error": f"Model '{model_key}' is not available.",
                        "available_models": list(current_artifacts.models.keys()),
                    }
                ),
                400,
            )

        raw_url = payload.get("url")
        if raw_url is not None and not isinstance(raw_url, str):
            return jsonify({"error": "Field 'url' must be a string."}), 400

        cleaned_url, validation_error = validate_url_input(raw_url)
        if validation_error or cleaned_url is None:
            return jsonify({"error": validation_error}), 400

        return jsonify(_predict_url(current_artifacts, cleaned_url, model_key)), 200

    @app.get("/health")
    def health() -> tuple[Any, int]:
        current_artifacts: LoadedArtifacts = app.config["ARTIFACTS"]
        return (
            jsonify(
                {
                    "status": "ok" if current_artifacts.is_ready else "degraded",
                    "loaded_models": list(current_artifacts.models.keys()),
                    "load_errors": current_artifacts.load_errors,
                    "url_only": True,
                }
            ),
            200 if current_artifacts.is_ready else 503,
        )

    return app


app = create_app()


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
