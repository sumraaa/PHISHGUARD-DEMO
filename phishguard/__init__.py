"""Core data-loading and URL-only feature-extraction modules for PHISHGUARD."""

from phishguard.data import (
    LABEL_LEGITIMATE,
    LABEL_NAMES,
    LABEL_PHISHING,
    DatasetSummary,
    LoadedDataset,
    load_url_dataset,
    map_numeric_label,
)
from phishguard.features import (
    FEATURE_NAMES,
    SUSPICIOUS_KEYWORDS,
    URL_SHORTENERS,
    ParsedURL,
    extract_features_batch,
    extract_url_feature_vector,
    extract_url_features,
    parse_url_safely,
)

__all__ = [
    "FEATURE_NAMES",
    "SUSPICIOUS_KEYWORDS",
    "URL_SHORTENERS",
    "ParsedURL",
    "parse_url_safely",
    "extract_url_features",
    "extract_url_feature_vector",
    "extract_features_batch",
    "LABEL_LEGITIMATE",
    "LABEL_PHISHING",
    "LABEL_NAMES",
    "DatasetSummary",
    "LoadedDataset",
    "map_numeric_label",
    "load_url_dataset",
]
