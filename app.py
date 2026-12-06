"""Flask web interface for PHISHGUARD URL-only phishing detection.

Analyzes submitted URL strings strictly via lexical/structural feature
extraction; never fetches, resolves, or opens submitted URLs.
"""

from __future__ import annotations

import csv
import ipaddress
import json
import os
import re
import secrets
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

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

from phishguard.features import FEATURE_NAMES, extract_url_features, parse_url_safely

MAX_URL_LENGTH = 4096
ALLOWED_SCHEMES: frozenset[str] = frozenset({"http", "https"})
_SCHEME_WITH_SLASHES_RE = re.compile(r"^([a-zA-Z][a-zA-Z0-9+.-]*)://(.*)$")
_KNOWN_OTHER_SCHEME_RE = re.compile(
    r"^(javascript|data|vbscript|file|mailto|ftp|about|blob|tel|ws|wss):",
    re.IGNORECASE,
)
_NUMERIC_DOTTED_RE = re.compile(r"^\d+(?:\.\d+)*$")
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
        best_acc_row = max(comparison_rows, key=lambda r: float(r.get("Accuracy", 0.0)))
        best_f1_row = max(comparison_rows, key=lambda r: float(r.get("F1-score", 0.0)))
        best_auc_row = max(comparison_rows, key=lambda r: float(r.get("ROC-AUC", 0.0)))
        best_prec_row = max(comparison_rows, key=lambda r: float(r.get("Precision", 0.0)))
        lowest_fpr_row = min(
            comparison_rows, key=lambda r: float(r.get("False Positive Rate", 1.0))
        )
        max_fpr = max(float(r.get("False Positive Rate", 0.0)) for r in comparison_rows)
        comparison_lead_note = (
            f"{best_acc_row['Model']} leads held-out accuracy ({float(best_acc_row['Accuracy']) * 100:.2f}%), "
            f"{best_f1_row['Model']} leads F1-score ({float(best_f1_row['F1-score']) * 100:.2f}%), "
            f"{best_auc_row['Model']} leads ROC-AUC ({float(best_auc_row['ROC-AUC']):.4f}), and "
            f"{lowest_fpr_row['Model']} has the lowest false-positive rate ({float(lowest_fpr_row['False Positive Rate']) * 100:.3f}%; precision {float(best_prec_row['Precision']) * 100:.2f}% top). "
            "Overall differences across the three models are very small."
        )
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
            "comparison_lead_note": comparison_lead_note,
        }

    # Build request-time view structures matching the research layout without hardcoded values
    metric_table: list[dict[str, Any]] = []
    error_chart: dict[str, Any] = {}
    fpr_bars: list[dict[str, Any]] = []
    confusion_cards: list[dict[str, Any]] = []

    if comparison_rows:
        metric_specs = [
            ("Accuracy", "Accuracy", "float5", "max"),
            ("Precision", "Precision", "float5", "max"),
            ("Recall", "Recall", "float5", "max"),
            ("F1-score", "F1-score", "float5", "max"),
            ("False-positive rate", "False Positive Rate", "pct3", "min"),
            ("ROC-AUC", "ROC-AUC", "float5", "max"),
        ]
        for label, key, fmt_kind, goal in metric_specs:
            vals = [float(r.get(key, 0.0)) for r in comparison_rows]
            best_val = max(vals) if goal == "max" else min(vals)
            cells = []
            for v in vals:
                display = f"{v * 100:.3f}%" if fmt_kind == "pct3" else f"{v:.5f}"
                cells.append({"display": display, "is_best": v == best_val})
            metric_table.append({"label": label, "cells": cells})

        # Grouped bar SVG geometry for FP & FN (counts start at 0)
        raw_max_err = max(
            [int(r.get("FP", 0)) for r in comparison_rows]
            + [int(r.get("FN", 0)) for r in comparison_rows]
            + [1]
        )
        step_unit = 25 if raw_max_err <= 200 else 50
        y_max = max(100 if raw_max_err <= 100 else ((raw_max_err + step_unit - 1) // step_unit) * step_unit, 4)
        svg_w, svg_h, pad_l = 480, 250, 28
        plot_h = svg_h - 44
        n_models = len(comparison_rows)
        step_x = (svg_w - pad_l) / max(n_models, 1)
        bw, gap = 34, 8
        gw = 2 * bw + gap
        gridlines = []
        for g in range(5):
            val = round(y_max * g / 4)
            y = round(10 + plot_h * (1 - g / 4), 2)
            gridlines.append({"y": y, "label_y": round(y + 4, 2), "val": val})
        groups = []
        for idx, row in enumerate(comparison_rows):
            fp_val = int(row.get("FP", 0))
            fn_val = int(row.get("FN", 0))
            x0 = pad_l + step_x * idx + (step_x - gw) / 2
            fp_h = round(plot_h * fp_val / y_max, 2)
            fn_h = round(plot_h * fn_val / y_max, 2)
            fp_y = round(svg_h - 34 - fp_h, 2)
            fn_y = round(svg_h - 34 - fn_h, 2)
            groups.append(
                {
                    "model": row["Model"],
                    "label_x": round(pad_l + step_x * idx + step_x / 2, 2),
                    "label_y": svg_h - 10,
                    "fp_x": round(x0, 2),
                    "fp_y": fp_y,
                    "fp_w": bw,
                    "fp_h": fp_h,
                    "fp_val": fp_val,
                    "fp_val_x": round(x0 + bw / 2, 2),
                    "fp_val_y": round(fp_y - 6, 2),
                    "fn_x": round(x0 + bw + gap, 2),
                    "fn_y": fn_y,
                    "fn_w": bw,
                    "fn_h": fn_h,
                    "fn_val": fn_val,
                    "fn_val_x": round(x0 + bw + gap + bw / 2, 2),
                    "fn_val_y": round(fn_y - 6, 2),
                }
            )
        error_chart = {
            "width": svg_w,
            "height": svg_h,
            "pad_l": pad_l,
            "gridlines": gridlines,
            "groups": groups,
        }

        max_fpr_val = max(float(r.get("False Positive Rate", 0.0)) for r in comparison_rows)
        for row in comparison_rows:
            fpr_val = float(row.get("False Positive Rate", 0.0))
            width_pct = round((fpr_val / max_fpr_val) * 100.0, 2) if max_fpr_val > 0 else 0.0
            fpr_bars.append(
                {
                    "model": row["Model"],
                    "display": f"{fpr_val * 100:.3f}%",
                    "width_pct": width_pct,
                }
            )

        for row in comparison_rows:
            confusion_cards.append(
                {
                    "model": row["Model"],
                    "tn": int(row.get("TN", 0)),
                    "fp": int(row.get("FP", 0)),
                    "fn": int(row.get("FN", 0)),
                    "tp": int(row.get("TP", 0)),
                }
            )

    # Read test-set metadata fresh from outputs/models/metadata.json when available
    live_dataset_context = dict(artifacts.dataset_context)
    meta_file = root / "models" / "metadata.json"
    if meta_file.is_file():
        try:
            meta_json = json.loads(meta_file.read_text(encoding="utf-8"))
            split_meta = meta_json.get("split", {})
            ds_meta = meta_json.get("dataset_summary", {})
            if split_meta.get("test_rows") is not None:
                live_dataset_context["test_rows"] = split_meta.get("test_rows")
            if split_meta.get("test_size") is not None:
                live_dataset_context["test_size"] = split_meta.get("test_size")
            if ds_meta.get("source_path"):
                live_dataset_context["source_path"] = ds_meta.get("source_path")
        except (OSError, json.JSONDecodeError):
            pass

    if not live_dataset_context.get("test_rows") and comparison_rows:
        first = comparison_rows[0]
        live_dataset_context["test_rows"] = (
            int(first.get("TN", 0))
            + int(first.get("FP", 0))
            + int(first.get("FN", 0))
            + int(first.get("TP", 0))
        )

    feat_imp_model_key = (
        "xgboost"
        if "xgboost" in feature_importances
        else next(iter(feature_importances), None)
    )
    feature_importance_view = (
        {
            "model_key": feat_imp_model_key,
            "model_name": artifacts.model_labels.get(feat_imp_model_key, feat_imp_model_key),
            "items": feature_importances[feat_imp_model_key],
        }
        if feat_imp_model_key
        else None
    )

    return {
        "has_comparison": len(comparison_rows) > 0,
        "source_file": source_file,
        "comparison_rows": comparison_rows,
        "dataset_context": live_dataset_context,
        "available_plots": available_plots,
        "feature_importances": feature_importances,
        "feature_importance_view": feature_importance_view,
        "metric_table": metric_table,
        "error_chart": error_chart,
        "fpr_bars": fpr_bars,
        "confusion_cards": confusion_cards,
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


def _is_valid_hostname_label(label: str) -> bool:
    """Validate one dot-separated hostname label cleanly without network calls."""
    if not label or len(label) > 63:
        return False
    if label.startswith("-") or label.endswith("-"):
        return False
    return all(ch.isalnum() or ch == "-" for ch in label)


def _validate_hostport(hostport: str, *, require_domain_tld: bool = False) -> str | None:
    """Validate authority host and optional port; return an error message or None."""
    if not hostport:
        return "URL is missing a hostname."

    if hostport.startswith("["):
        end_bracket = hostport.find("]")
        if end_bracket == -1:
            return "URL has a malformed IPv6 host (missing closing bracket)."
        ip_literal = hostport[1:end_bracket]
        tail = hostport[end_bracket + 1 :]
        if not ip_literal:
            return "URL is missing an IPv6 hostname inside brackets."
        try:
            ipaddress.IPv6Address(ip_literal)
        except ValueError:
            return "URL contains a malformed IPv6 address."
        if tail:
            if not tail.startswith(":") or len(tail) < 2:
                return "URL contains a malformed port after the IPv6 host."
            port_str = tail[1:]
            if not (port_str.isascii() and port_str.isdigit()):
                return "URL port must be a number between 1 and 65535."
            port_num = int(port_str)
            if port_num < 1 or port_num > 65535:
                return "URL port must be between 1 and 65535."
        return None

    if "[" in hostport or "]" in hostport:
        return "URL contains malformed brackets in the hostname."

    if ":" in hostport:
        if hostport.count(":") > 1:
            return "URL contains a malformed host or port."
        host, _, port_str = hostport.partition(":")
        if not host:
            return "URL is missing a hostname before the port."
        if not (port_str and port_str.isascii() and port_str.isdigit()):
            return "URL port must be a number between 1 and 65535."
        port_num = int(port_str)
        if port_num < 1 or port_num > 65535:
            return "URL port must be between 1 and 65535."
    else:
        host = hostport

    if len(host) > 253 or host.startswith(".") or host.endswith(".") or ".." in host:
        return "URL contains a malformed hostname."

    if _NUMERIC_DOTTED_RE.fullmatch(host):
        if host.count(".") != 3:
            return "URL contains an incomplete or malformed IPv4 address."
        try:
            ipaddress.IPv4Address(host)
        except ValueError:
            return "URL contains an out-of-range or malformed IPv4 address."
        return None

    labels = host.split(".")
    if len(labels) > 1 and labels[-1].isascii() and labels[-1].isdigit():
        return "URL hostname has an invalid numeric top-level label."
    if not all(_is_valid_hostname_label(label) for label in labels):
        return "URL contains an invalid character or empty label in the hostname."

    if require_domain_tld:
        if len(labels) < 2:
            return "Incomplete URL or hostname. Enter a full domain like example.com or a complete http:// or https:// URL."
        tld = labels[-1]
        if len(tld) < 2 or not any(ch.isalpha() for ch in tld):
            return "URL hostname has an incomplete top-level domain."

    return None


def validate_url_input(raw_url: str | None) -> tuple[str | None, str | None]:
    """Validate URL or bare hostname syntax locally and normalize schemeless hosts to https://."""
    if raw_url is None:
        return None, "Please enter a URL or domain name (for example, example.com or https://example.com)."

    if any(ord(ch) < 32 or ord(ch) == 127 for ch in raw_url):
        return None, "URL contains invalid control or newline characters."

    cleaned = raw_url.strip()
    if not cleaned:
        return None, "Please enter a non-empty URL or domain name."

    if any(ch.isspace() for ch in cleaned):
        return None, "URL cannot contain spaces or whitespace characters."

    if len(cleaned) > MAX_URL_LENGTH:
        return None, f"URL exceeds maximum supported length of {MAX_URL_LENGTH} characters."

    scheme_match = _SCHEME_WITH_SLASHES_RE.match(cleaned)
    if scheme_match is not None:
        scheme = scheme_match.group(1).lower()
        if scheme not in ALLOWED_SCHEMES:
            return None, f"Unsupported scheme '{scheme}://'. Only http:// and https:// URLs are supported."
        after_scheme = scheme_match.group(2)
        normalized = cleaned
        require_domain_tld = False
    else:
        if _KNOWN_OTHER_SCHEME_RE.match(cleaned) or cleaned.lower().startswith(("http:/", "https:/", "://", "//")):
            return None, "Unsupported or malformed URL scheme. Only http:// and https:// URLs or bare hostnames are supported."
        candidate_authority = re.split(r"[/?#]", cleaned, maxsplit=1)[0]
        if ":" in candidate_authority and not candidate_authority.startswith("["):
            _, _, maybe_port = candidate_authority.partition(":")
            if not (maybe_port and maybe_port.isascii() and maybe_port.isdigit()):
                return None, "Unsupported or malformed URL scheme or port."
        after_scheme = cleaned
        normalized = f"https://{cleaned}"
        if len(normalized) > MAX_URL_LENGTH:
            return None, f"URL exceeds maximum supported length of {MAX_URL_LENGTH} characters."
        require_domain_tld = True

    authority = re.split(r"[/?#]", after_scheme, maxsplit=1)[0]
    if "\\" in authority:
        return None, "URL contains an invalid backslash in the hostname."
    if not authority:
        return None, "URL is missing a hostname."

    if "@" in authority:
        if scheme_match is None:
            return None, "Include http:// or https:// explicitly when specifying '@' in the authority, or enter a domain name."
        userinfo, _, hostport = authority.rpartition("@")
        if "@" in userinfo or not hostport:
            return None, "URL contains a malformed authority or missing hostname."
    else:
        hostport = authority

    host_error = _validate_hostport(hostport, require_domain_tld=require_domain_tld)
    if host_error is not None:
        return None, host_error

    try:
        parsed = urlsplit(normalized)
        parsed_host = parsed.hostname
        _ = parsed.port
    except ValueError:
        return None, "URL has a malformed host or port."

    if parsed.scheme.lower() not in ALLOWED_SCHEMES or not parsed_host:
        return None, "URL must resolve to http:// or https:// with a valid hostname."

    return normalized, None


def build_explanation(feature_map: dict[str, int], predicted_label: str) -> list[str]:
    """Generate factual lexical/structural notes strictly from the 22 extracted features."""
    notes: list[str] = []

    if feature_map["has_https"] == 1:
        notes.append("Scheme is HTTPS (has_https = 1).")
    else:
        notes.append("Scheme is HTTP, not HTTPS (has_https = 0).")

    if feature_map["has_ip_address"] == 1:
        notes.append("Host parses as an IP address (has_ip_address = 1).")
    else:
        notes.append("Host is a domain name, not an IP literal (has_ip_address = 0).")

    if feature_map["has_url_shortener"] == 1:
        notes.append("Hostname matches a configured URL shortener (has_url_shortener = 1).")

    if feature_map["has_suspicious_keyword"] == 1:
        notes.append("Lowercased URL matches a configured keyword such as login, verify, secure, or account (has_suspicious_keyword = 1).")
    else:
        notes.append("No configured keyword matched in URL text (has_suspicious_keyword = 0).")

    if feature_map["has_port"] == 1:
        notes.append("Explicit port number is present (has_port = 1).")

    if feature_map["has_ip_address"] == 0:
        notes.append(f"Subdomain labels beyond root domain: {feature_map['subdomain_count']}.")

    if feature_map["count_query_parameters"] > 0:
        notes.append(
            f"Query parameters: {feature_map['count_query_parameters']} "
            f"(query_length = {feature_map['query_length']})."
        )

    notes.append(
        f"Lengths & counts: {feature_map['url_length']} total chars "
        f"(host {feature_map['hostname_length']}, path {feature_map['path_length']}), "
        f"{feature_map['count_dots']} dots, {feature_map['count_slash']} slashes, "
        f"{feature_map['count_digits']} digits, {feature_map['count_letters']} letters, "
        f"{feature_map['count_special_chars']} non-alphanumeric chars."
    )

    return notes


def build_signal_highlights(feature_map: dict[str, int]) -> list[dict[str, str]]:
    """Build a concise, strictly factual subset of extracted URL inputs for display."""
    return [
        {
            "label": "Scheme",
            "value": "HTTPS (has_https = 1)" if feature_map["has_https"] == 1 else "HTTP (has_https = 0)",
        },
        {
            "label": "IP address host",
            "value": f"Yes (has_ip_address = 1)" if feature_map["has_ip_address"] == 1 else "No (has_ip_address = 0)",
        },
        {
            "label": "Subdomain count",
            "value": str(feature_map["subdomain_count"]),
        },
        {
            "label": "Explicit port",
            "value": "Yes (has_port = 1)" if feature_map["has_port"] == 1 else "No (has_port = 0)",
        },
        {
            "label": "Configured keyword",
            "value": "Matched (has_suspicious_keyword = 1)" if feature_map["has_suspicious_keyword"] == 1 else "None matched (has_suspicious_keyword = 0)",
        },
        {
            "label": "Configured shortener host",
            "value": "Yes (has_url_shortener = 1)" if feature_map["has_url_shortener"] == 1 else "No (has_url_shortener = 0)",
        },
        {
            "label": "URL / host / path length",
            "value": f"{feature_map['url_length']} / {feature_map['hostname_length']} / {feature_map['path_length']} chars",
        },
        {
            "label": "Query parameters",
            "value": f"{feature_map['count_query_parameters']} (query_length = {feature_map['query_length']})",
        },
    ]


def build_url_profile(url: str, feature_map: dict[str, int]) -> dict[str, Any]:
    """Return normalized URL structural components derived from parse_url_safely."""
    parsed = parse_url_safely(url)
    return {
        "normalized_url": parsed.raw_url,
        "scheme": parsed.scheme,
        "hostname": parsed.hostname,
        "path": parsed.path,
        "query_parameter_count": feature_map["count_query_parameters"],
        "url_length": feature_map["url_length"],
    }


def build_feature_stats(feature_map: dict[str, int]) -> dict[str, Any]:
    """Build threshold-free URL statistics directly from the shared 22 features."""
    url_len = max(feature_map["url_length"], 0)
    digits = feature_map["count_digits"]
    specials = feature_map["count_special_chars"]
    letters = feature_map["count_letters"]
    subdomains = feature_map["subdomain_count"]
    query_params = feature_map["count_query_parameters"]

    host_len = feature_map["hostname_length"]
    path_len = feature_map["path_length"]
    query_len = feature_map["query_length"]

    digit_ratio_pct = round((digits / url_len) * 100.0, 2) if url_len > 0 else 0.0
    special_ratio_pct = round((specials / url_len) * 100.0, 2) if url_len > 0 else 0.0
    letter_ratio_pct = round((letters / url_len) * 100.0, 2) if url_len > 0 else 0.0

    host_share_pct = round((host_len / url_len) * 100.0, 2) if url_len > 0 else 0.0
    path_share_pct = round((path_len / url_len) * 100.0, 2) if url_len > 0 else 0.0
    query_share_pct = round((query_len / url_len) * 100.0, 2) if url_len > 0 else 0.0

    max_count = max(subdomains, query_params, 1)
    subdomain_bar_pct = round((subdomains / max_count) * 100.0, 2)
    query_bar_pct = round((query_params / max_count) * 100.0, 2)

    return {
        "url_length": url_len,
        "url_length_display": f"{url_len} chars",
        "segments": {
            "host_len": host_len,
            "path_len": path_len,
            "query_len": query_len,
            "host_share_pct": host_share_pct,
            "path_share_pct": path_share_pct,
            "query_share_pct": query_share_pct,
            "host_x_svg": 0.0,
            "host_w_svg": round(host_share_pct * 4.0, 2),
            "path_x_svg": round(host_share_pct * 4.0, 2),
            "path_w_svg": round(path_share_pct * 4.0, 2),
            "query_x_svg": round((host_share_pct + path_share_pct) * 4.0, 2),
            "query_w_svg": round(query_share_pct * 4.0, 2),
        },
        "ratio_items": [
            {
                "key": "digit_ratio",
                "label": "Digit ratio",
                "feature_source": "count_digits / url_length",
                "count": digits,
                "value_pct": digit_ratio_pct,
                "display_value": f"{digit_ratio_pct:.1f}% ({digits} / {url_len})",
                "bar_pct": digit_ratio_pct,
            },
            {
                "key": "special_char_ratio",
                "label": "Special-character ratio",
                "feature_source": "count_special_chars / url_length",
                "count": specials,
                "value_pct": special_ratio_pct,
                "display_value": f"{special_ratio_pct:.1f}% ({specials} / {url_len})",
                "bar_pct": special_ratio_pct,
            },
        ],
        "count_items": [
            {
                "key": "subdomain_count",
                "label": "Subdomain count",
                "feature_name": "subdomain_count",
                "value": subdomains,
                "display_value": str(subdomains),
                "sub_detail": "Labels beyond root domain (feature: subdomain_count)",
                "bar_pct": subdomain_bar_pct,
            },
            {
                "key": "count_query_parameters",
                "label": "Query-parameter count",
                "feature_name": "count_query_parameters",
                "value": query_params,
                "display_value": str(query_params),
                "sub_detail": f"Query string length: {query_len} chars (feature: count_query_parameters)",
                "bar_pct": query_bar_pct,
            },
        ],
        "max_count_scale": max_count,
        "letter_ratio_pct": letter_ratio_pct,
        "digit_ratio_pct": digit_ratio_pct,
        "special_ratio_pct": special_ratio_pct,
    }


def build_signal_chips(feature_map: dict[str, int]) -> list[dict[str, Any]]:
    """Build the 8 signal chips strictly from real extracted features and documented highlight states."""
    return [
        {
            "label": "HTTPS",
            "value": "yes" if feature_map["has_https"] else "no",
            "warn": False,
        },
        {
            "label": "IP address as host",
            "value": "yes" if feature_map["has_ip_address"] else "no",
            "warn": bool(feature_map["has_ip_address"]),
        },
        {
            "label": "Subdomains",
            "value": str(feature_map["subdomain_count"]),
            "warn": feature_map["subdomain_count"] >= 3,
        },
        {
            "label": "Explicit port",
            "value": "yes" if feature_map["has_port"] else "no",
            "warn": bool(feature_map["has_port"]),
        },
        {
            "label": "Suspicious keyword",
            "value": "matched" if feature_map["has_suspicious_keyword"] else "none",
            "warn": bool(feature_map["has_suspicious_keyword"]),
        },
        {
            "label": "URL shortener",
            "value": "yes" if feature_map["has_url_shortener"] else "no",
            "warn": bool(feature_map["has_url_shortener"]),
        },
        {
            "label": "Length",
            "value": f"{feature_map['url_length']} characters",
            "warn": feature_map["url_length"] > 75,
        },
        {
            "label": "Query parameters",
            "value": str(feature_map["count_query_parameters"]),
            "warn": False,
        },
    ]


def _predict_from_features(
    artifacts: LoadedArtifacts,
    url: str,
    model_key: str,
    features_array: np.ndarray,
    feature_map: dict[str, int],
    *,
    submitted_url: str | None = None,
) -> dict[str, Any]:
    """Run inference for one model using pre-extracted URL features."""
    estimator = artifacts.models[model_key]
    probabilities: dict[str, float] | None = None
    if hasattr(estimator, "predict_proba_from_inputs"):
        probs = estimator.predict_proba_from_inputs(features_array, [url])[0]
    elif hasattr(estimator, "predict_proba"):
        probs = estimator.predict_proba(features_array)[0]
    else:
        probs = None

    if probs is not None:
        classes = list(
            getattr(estimator, "classes_", [artifacts.negative_class, artifacts.positive_class])
        )
        prob_by_class = {int(cls): float(prob) for cls, prob in zip(classes, probs)}
        probabilities = {
            "legitimate": prob_by_class.get(artifacts.negative_class, 0.0),
            "phishing": prob_by_class.get(artifacts.positive_class, 0.0),
        }

    if hasattr(estimator, "predict_from_inputs"):
        predicted_class = int(estimator.predict_from_inputs(features_array, [url])[0])
    else:
        predicted_class = int(estimator.predict(features_array)[0])
    raw_label = artifacts.label_mapping.get(
        predicted_class, "phishing" if predicted_class == artifacts.positive_class else "legitimate"
    )
    prediction_title = raw_label.capitalize()

    return {
        "url": url,
        "submitted_url": submitted_url if submitted_url is not None else url,
        "model_key": model_key,
        "model_name": artifacts.model_labels[model_key],
        "predicted_class": predicted_class,
        "prediction": prediction_title,
        "is_phishing": predicted_class == artifacts.positive_class,
        "probabilities": probabilities,
        "explanation": build_explanation(feature_map, prediction_title),
        "signal_highlights": build_signal_highlights(feature_map),
        "signal_chips": build_signal_chips(feature_map),
        "url_profile": build_url_profile(url, feature_map),
        "feature_stats": build_feature_stats(feature_map),
        "features": feature_map,
        "disclaimer": SAFETY_DISCLAIMER,
    }


def _predict_url(
    artifacts: LoadedArtifacts,
    url: str,
    model_key: str,
    *,
    submitted_url: str | None = None,
) -> dict[str, Any]:
    """Run feature extraction and model inference using training metadata order."""
    feature_map = extract_url_features(url)
    ordered_vector = [feature_map[name] for name in artifacts.feature_names]
    features_array = np.asarray([ordered_vector], dtype=np.float32)
    return _predict_from_features(
        artifacts,
        url,
        model_key,
        features_array,
        feature_map,
        submitted_url=submitted_url,
    )


def build_model_comparisons(
    artifacts: LoadedArtifacts,
    result: dict[str, Any],
) -> list[dict[str, Any]]:
    """Run each saved model on the same extracted features for side-by-side comparison."""
    feature_map = result["features"]
    ordered_vector = [feature_map[name] for name in artifacts.feature_names]
    features_array = np.asarray([ordered_vector], dtype=np.float32)
    url = result["url"]
    selected_key = result["model_key"]

    order = ["decision_tree", "random_forest", "xgboost"]
    keys = [k for k in order if k in artifacts.models] + [
        k for k in artifacts.models if k not in order
    ]

    rows: list[dict[str, Any]] = []
    for key in keys:
        if key == selected_key:
            model_res = result
        else:
            model_res = _predict_from_features(
                artifacts,
                url,
                key,
                features_array,
                feature_map,
                submitted_url=result["submitted_url"],
            )
        probs = model_res.get("probabilities")
        phish_pct = round(probs["phishing"] * 100.0, 4) if probs else None
        rows.append(
            {
                "model_key": key,
                "model_name": model_res["model_name"],
                "is_phishing": model_res["is_phishing"],
                "prediction": model_res["prediction"],
                "phish_pct": phish_pct,
                "bar_width": round(max(phish_pct, 1.5), 2) if phish_pct is not None else None,
                "is_selected": key == selected_key,
            }
        )
    return rows


def ordered_scanner_models(artifacts: LoadedArtifacts) -> list[tuple[str, str]]:
    """Return (key, label) pairs ordered with XGBoost, Random Forest, Decision Tree first."""
    order = ["xgboost", "random_forest", "decision_tree"]
    keys = [k for k in order if k in artifacts.model_labels] + [
        k for k in artifacts.model_labels if k not in order
    ]
    return [(k, artifacts.model_labels[k]) for k in keys]


def create_app(
    models_dir: str | Path = "outputs/models",
    outputs_dir: str | Path | None = None,
) -> Flask:
    """Create and configure the PHISHGUARD Flask application."""
    app = Flask(__name__)
    app.secret_key = os.environ.get("FLASK_SECRET_KEY") or secrets.token_hex(32)
    base_dir = Path(__file__).resolve().parent
    resolved_models_dir = Path(models_dir)
    if not resolved_models_dir.is_absolute() and not resolved_models_dir.exists():
        candidate_models_dir = base_dir / resolved_models_dir
        if candidate_models_dir.exists():
            resolved_models_dir = candidate_models_dir
    resolved_outputs_dir = (
        Path(outputs_dir) if outputs_dir is not None else resolved_models_dir.parent
    )
    artifacts = load_artifacts(models_dir=resolved_models_dir)
    research_results = load_research_results(resolved_outputs_dir, artifacts)
    app.config["ARTIFACTS"] = artifacts
    app.config["RESEARCH_RESULTS"] = research_results
    app.config["OUTPUTS_DIR"] = resolved_outputs_dir
    scan_store: OrderedDict[str, dict[str, str]] = OrderedDict()
    app.config["SCAN_STORE"] = scan_store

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

    def _execute_scan(
        current_artifacts: LoadedArtifacts,
        submitted_url: str,
        selected_model: str,
    ) -> tuple[dict[str, Any] | None, str | None, int]:
        """Validate model/URL syntax before running model prediction."""
        if not current_artifacts.is_ready:
            return (
                None,
                "No trained models are currently available. Please run train_models.py first.",
                503,
            )
        if selected_model not in current_artifacts.models:
            return None, f"Selected model '{selected_model}' is not available.", 400

        cleaned_url, validation_error = validate_url_input(submitted_url)
        if validation_error or cleaned_url is None:
            return None, validation_error, 400

        try:
            result = _predict_url(
                current_artifacts,
                cleaned_url,
                selected_model,
                submitted_url=submitted_url,
            )
        except Exception:  # noqa: BLE001
            return None, "Prediction failed for the selected model. Please try again.", 500

        scan_id = secrets.token_urlsafe(16)
        scan_store[scan_id] = {
            "url": cleaned_url,
            "submitted_url": submitted_url,
            "model": selected_model,
        }
        while len(scan_store) > 256:
            scan_store.popitem(last=False)
        session["last_scan_id"] = scan_id
        return result, None, 200

    def _render_scanner(
        current_artifacts: LoadedArtifacts,
        submitted_url: str = "",
        selected_model: str = default_model_key,
        error_message: str | None = None,
        status_code: int = 200,
    ) -> tuple[str, int]:
        return (
            render_template(
                "scanner.html",
                active_page="scanner",
                artifacts=current_artifacts,
                scanner_models=ordered_scanner_models(current_artifacts),
                submitted_url=submitted_url,
                selected_model=selected_model,
                error_message=error_message,
                disclaimer=SAFETY_DISCLAIMER,
            ),
            status_code,
        )

    def _render_analysis(
        current_artifacts: LoadedArtifacts,
        result: dict[str, Any],
    ) -> tuple[str, int]:
        return (
            render_template(
                "analysis.html",
                active_page="analysis",
                artifacts=current_artifacts,
                result=result,
                model_comparisons=build_model_comparisons(current_artifacts, result),
                disclaimer=SAFETY_DISCLAIMER,
            ),
            200,
        )

    @app.route("/", methods=["GET", "POST"])
    def index() -> tuple[str, int] | str:
        current_artifacts: LoadedArtifacts = app.config["ARTIFACTS"]
        if request.method == "POST":
            submitted_url = request.form.get("url", "")
            selected_model = request.form.get("model", default_model_key)
            result, error_message, status_code = _execute_scan(
                current_artifacts, submitted_url, selected_model
            )
            if result is not None:
                return _render_analysis(current_artifacts, result)
            return _render_scanner(
                current_artifacts,
                submitted_url=submitted_url,
                selected_model=selected_model,
                error_message=error_message,
                status_code=status_code,
            )

        return _render_scanner(current_artifacts)

    @app.route("/analysis", methods=["GET", "POST"])
    def analysis() -> Any:
        current_artifacts: LoadedArtifacts = app.config["ARTIFACTS"]

        if request.method == "POST":
            wants_json = request.is_json or (
                "application/json" in request.headers.get("Accept", "")
            )
            if request.is_json:
                payload = request.get_json(silent=True)
                if not isinstance(payload, dict):
                    return jsonify({"error": "Request body must be a JSON object."}), 400
                submitted_url = payload.get("url", "")
                if not isinstance(submitted_url, str):
                    return jsonify({"error": "Field 'url' must be a string."}), 400
                selected_model = str(payload.get("model", default_model_key))
            else:
                submitted_url = request.form.get("url", "")
                selected_model = request.form.get("model", default_model_key)

            result, error_message, status_code = _execute_scan(
                current_artifacts, submitted_url, selected_model
            )
            if result is None:
                if wants_json:
                    return jsonify({"error": error_message}), status_code
                return _render_scanner(
                    current_artifacts,
                    submitted_url=submitted_url,
                    selected_model=selected_model,
                    error_message=error_message,
                    status_code=status_code,
                )

            if wants_json:
                return jsonify(result), 200
            return _render_analysis(current_artifacts, result)

        scan_id = session.get("last_scan_id")
        saved = scan_store.get(scan_id) if isinstance(scan_id, str) else None
        if (
            not current_artifacts.is_ready
            or not isinstance(saved, dict)
            or not isinstance(saved.get("url"), str)
            or saved.get("model") not in current_artifacts.models
        ):
            return redirect(url_for("index"))

        cleaned_saved_url, validation_error = validate_url_input(saved["url"])
        if validation_error or cleaned_saved_url is None:
            return redirect(url_for("index"))

        saved_submitted_url = (
            saved.get("submitted_url")
            if isinstance(saved.get("submitted_url"), str)
            else cleaned_saved_url
        )
        try:
            result = _predict_url(
                current_artifacts,
                cleaned_saved_url,
                saved["model"],
                submitted_url=saved_submitted_url,
            )
        except Exception:  # noqa: BLE001
            return redirect(url_for("index"))

        html, _ = _render_analysis(current_artifacts, result)
        return html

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

        return (
            jsonify(
                _predict_url(
                    current_artifacts,
                    cleaned_url,
                    model_key,
                    submitted_url=raw_url,
                )
            ),
            200,
        )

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
