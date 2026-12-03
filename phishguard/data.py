"""Dataset loading, validation, URL deduplication, and explicit label mapping.

Only the specified URL and label columns are read and retained; all precomputed
webpage/page columns in PhiUSIIL or other CSVs are strictly ignored.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

LABEL_LEGITIMATE = 0
LABEL_PHISHING = 1
LABEL_NAMES: dict[int, str] = {
    LABEL_LEGITIMATE: "legitimate",
    LABEL_PHISHING: "phishing",
}

LabelConvention = Literal["one-is-legitimate", "one-is-phishing"]
VALID_LABEL_CONVENTIONS: tuple[str, ...] = ("one-is-legitimate", "one-is-phishing")


@dataclass(frozen=True)
class DatasetSummary:
    """Audit summary of CSV cleaning, deduplication, and label mapping."""

    source_path: str
    url_column: str
    label_column: str
    numeric_label_convention: str
    total_columns_in_csv: int
    ignored_columns_count: int
    raw_rows: int
    missing_rows_dropped: int
    duplicate_urls_dropped: int
    conflicting_duplicate_urls: int
    clean_rows: int
    legitimate_count: int
    phishing_count: int


@dataclass(frozen=True)
class LoadedDataset:
    """Cleaned URL strings, normalized binary labels (0=legitimate, 1=phishing), and stats."""

    urls: list[str]
    labels: list[int]
    summary: DatasetSummary


def _parse_binary_source_label(raw_value: object) -> int:
    """Parse a raw numeric CSV label into exact integer 0 or 1."""
    if raw_value is None or isinstance(raw_value, bool):
        raise ValueError(f"Invalid binary label value: {raw_value!r}")

    if isinstance(raw_value, int):
        if raw_value in (0, 1):
            return raw_value
        raise ValueError(f"Expected binary label 0 or 1, got {raw_value!r}")

    if isinstance(raw_value, float):
        if raw_value in (0.0, 1.0):
            return int(raw_value)
        raise ValueError(f"Expected binary label 0 or 1, got {raw_value!r}")

    text = str(raw_value).strip()
    if text in {"0", "0.0"}:
        return 0
    if text in {"1", "1.0"}:
        return 1
    raise ValueError(f"Expected binary label 0 or 1, got {raw_value!r}")


def map_numeric_label(
    raw_value: object,
    convention: LabelConvention = "one-is-legitimate",
) -> int:
    """Map source numeric label to internal target (0=legitimate, 1=phishing).

    For PhiUSIIL, source ``1`` means legitimate and ``0`` means phishing, so
    ``convention="one-is-legitimate"`` inverts ``1 -> 0`` and ``0 -> 1``.
    """
    if convention not in VALID_LABEL_CONVENTIONS:
        raise ValueError(
            f"Unsupported numeric label convention {convention!r}; "
            f"expected one of {VALID_LABEL_CONVENTIONS}"
        )

    source_int = _parse_binary_source_label(raw_value)
    if convention == "one-is-legitimate":
        return LABEL_LEGITIMATE if source_int == 1 else LABEL_PHISHING
    return LABEL_PHISHING if source_int == 1 else LABEL_LEGITIMATE


def _is_missing_field(value: object) -> bool:
    """Return True if a CSV cell value is None, empty, or a standard missing marker."""
    if value is None:
        return True
    text = str(value).strip()
    return text == "" or text.lower() in {"nan", "null", "none", "na"}


def load_url_dataset(
    csv_path: str | Path,
    url_column: str = "URL",
    label_column: str = "label",
    numeric_label_convention: LabelConvention = "one-is-legitimate",
    fail_on_label_conflict: bool = False,
) -> LoadedDataset:
    """Load, validate, deduplicate, and label-map URL records from a CSV file.

    Only ``url_column`` and ``label_column`` are inspected; all remaining CSV
    columns are ignored so models rely solely on URL-derived features.
    """
    if numeric_label_convention not in VALID_LABEL_CONVENTIONS:
        raise ValueError(
            f"Unsupported numeric label convention {numeric_label_convention!r}; "
            f"expected one of {VALID_LABEL_CONVENTIONS}"
        )

    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset CSV not found: {path}")

    urls: list[str] = []
    labels: list[int] = []
    seen_url_labels: dict[str, int] = {}
    conflicting_urls: set[str] = set()

    raw_rows = 0
    missing_rows_dropped = 0
    duplicate_urls_dropped = 0

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        try:
            header = next(reader)
        except StopIteration as exc:
            raise ValueError(f"Dataset CSV is empty: {path}") from exc

        if url_column not in header:
            raise ValueError(
                f"Missing URL column {url_column!r} in {path}. "
                f"Available columns: {header}"
            )
        if label_column not in header:
            raise ValueError(
                f"Missing label column {label_column!r} in {path}. "
                f"Available columns: {header}"
            )
        if url_column == label_column:
            raise ValueError("url_column and label_column must be distinct columns")

        url_idx = header.index(url_column)
        label_idx = header.index(label_column)
        min_required_cols = max(url_idx, label_idx) + 1

        for row_num, row in enumerate(reader, start=2):
            raw_rows += 1
            if len(row) < min_required_cols:
                missing_rows_dropped += 1
                continue

            raw_url = row[url_idx]
            raw_label = row[label_idx]

            if _is_missing_field(raw_url) or _is_missing_field(raw_label):
                missing_rows_dropped += 1
                continue

            trimmed_url = raw_url.strip()
            try:
                mapped_label = map_numeric_label(
                    raw_label, convention=numeric_label_convention
                )
            except ValueError as exc:
                raise ValueError(f"Invalid label at CSV row {row_num}: {exc}") from exc

            if trimmed_url in seen_url_labels:
                duplicate_urls_dropped += 1
                if seen_url_labels[trimmed_url] != mapped_label:
                    conflicting_urls.add(trimmed_url)
                    if fail_on_label_conflict:
                        raise ValueError(
                            f"Conflicting labels found for duplicate URL {trimmed_url!r}"
                        )
                continue

            seen_url_labels[trimmed_url] = mapped_label
            urls.append(trimmed_url)
            labels.append(mapped_label)

    if not urls:
        raise ValueError(f"No valid URL records remained after cleaning {path}")

    phishing_count = sum(labels)
    legitimate_count = len(labels) - phishing_count

    summary = DatasetSummary(
        source_path=str(path),
        url_column=url_column,
        label_column=label_column,
        numeric_label_convention=numeric_label_convention,
        total_columns_in_csv=len(header),
        ignored_columns_count=len(header) - 2,
        raw_rows=raw_rows,
        missing_rows_dropped=missing_rows_dropped,
        duplicate_urls_dropped=duplicate_urls_dropped,
        conflicting_duplicate_urls=len(conflicting_urls),
        clean_rows=len(urls),
        legitimate_count=legitimate_count,
        phishing_count=phishing_count,
    )
    return LoadedDataset(urls=urls, labels=labels, summary=summary)
