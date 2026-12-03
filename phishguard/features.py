"""Deterministic 22-feature URL-only lexical and structural extractor.

All features are derived strictly from the submitted URL string without making
network requests, DNS lookups, or reading webpage content.
"""

from __future__ import annotations

import ipaddress
import re
from dataclasses import dataclass
from typing import Iterable
from urllib.parse import urlsplit

FEATURE_NAMES: tuple[str, ...] = (
    "url_length",
    "hostname_length",
    "path_length",
    "query_length",
    "count_dots",
    "count_hyphens",
    "count_at",
    "count_question",
    "count_equals",
    "count_underscores",
    "count_percent",
    "count_slash",
    "count_digits",
    "count_letters",
    "count_special_chars",
    "has_https",
    "has_ip_address",
    "subdomain_count",
    "has_url_shortener",
    "has_suspicious_keyword",
    "has_port",
    "count_query_parameters",
)

URL_SHORTENERS: frozenset[str] = frozenset(
    {
        "bit.ly",
        "tinyurl.com",
        "t.co",
        "goo.gl",
        "ow.ly",
        "is.gd",
        "buff.ly",
        "adf.ly",
        "cutt.ly",
    }
)

SUSPICIOUS_KEYWORDS: tuple[str, ...] = (
    "login",
    "verify",
    "update",
    "secure",
    "account",
    "banking",
    "confirm",
    "password",
    "signin",
    "wallet",
    "suspend",
    "validate",
)

_SCHEME_PREFIX_RE = re.compile(r"^([a-zA-Z][a-zA-Z0-9+.-]*)://")


@dataclass(frozen=True)
class ParsedURL:
    """Normalized structural components extracted purely from URL text."""

    raw_url: str
    scheme: str
    hostname: str
    path: str
    query: str
    has_port: int


def _extract_host_and_port_from_netloc(netloc: str) -> tuple[str, int]:
    """Parse hostname and explicit-port flag from a netloc string safely."""
    hostport = netloc.rsplit("@", 1)[-1]
    if not hostport:
        return "", 0

    if hostport.startswith("["):
        if "]" in hostport:
            host_part, _, after = hostport[1:].partition("]")
            has_port = 1 if (after.startswith(":") and len(after) > 1) else 0
            return host_part.lower(), has_port
        return hostport.lower(), 0

    if ":" in hostport:
        host_part, _, port_part = hostport.rpartition(":")
        has_port = 1 if port_part != "" else 0
        return host_part.lower(), has_port

    return hostport.lower(), 0


def parse_url_safely(url: str) -> ParsedURL:
    """Parse URL components deterministically without throwing on malformed URLs.

    Trims leading and trailing whitespace before measuring and parsing. When no
    ``scheme://`` prefix is present, a synthetic ``http://`` prefix is used
    solely for structural host/path/query splitting while preserving ``scheme=""``
    so ``has_https`` remains ``0`` and ``raw_url`` stays unmodified.
    """
    if not isinstance(url, str):
        raise TypeError(f"Expected URL string, got {type(url).__name__}")

    raw_url = url.strip()
    if not raw_url:
        return ParsedURL(
            raw_url="",
            scheme="",
            hostname="",
            path="",
            query="",
            has_port=0,
        )

    scheme_match = _SCHEME_PREFIX_RE.match(raw_url)
    if scheme_match:
        scheme = scheme_match.group(1).lower()
        parse_target = raw_url
    elif raw_url.startswith("//"):
        scheme = ""
        parse_target = f"http:{raw_url}"
    else:
        scheme = ""
        parse_target = f"http://{raw_url}"

    try:
        parsed = urlsplit(parse_target)
    except ValueError:
        rest = parse_target.split("://", 1)[1] if "://" in parse_target else parse_target
        rest = rest.split("#", 1)[0]
        before_query, _, query = rest.partition("?")
        netloc, slash, path_rest = before_query.partition("/")
        path = f"/{path_rest}" if slash else ""
        hostname, has_port = _extract_host_and_port_from_netloc(netloc)
        return ParsedURL(
            raw_url=raw_url,
            scheme=scheme,
            hostname=hostname,
            path=path,
            query=query,
            has_port=has_port,
        )

    path = parsed.path or ""
    query = parsed.query or ""

    try:
        hostname = (parsed.hostname or "").lower()
    except ValueError:
        hostname, _ = _extract_host_and_port_from_netloc(parsed.netloc or "")

    try:
        has_port = 1 if parsed.port is not None else 0
    except ValueError:
        _, has_port = _extract_host_and_port_from_netloc(parsed.netloc or "")

    return ParsedURL(
        raw_url=raw_url,
        scheme=scheme,
        hostname=hostname,
        path=path,
        query=query,
        has_port=has_port,
    )


def _is_ip_address(hostname: str) -> int:
    """Return 1 if hostname parses as an IPv4 or IPv6 address, else 0."""
    if not hostname:
        return 0
    candidate = hostname.split("%", 1)[0]
    try:
        ipaddress.ip_address(candidate)
        return 1
    except ValueError:
        return 0


def _count_subdomains(hostname: str) -> int:
    """Count hostname components beyond the final two, lower-bounded at 0."""
    if not hostname:
        return 0
    parts = [part for part in hostname.split(".") if part]
    return max(0, len(parts) - 2)


def _count_query_parameters(query: str) -> int:
    """Count non-empty ampersand-separated components in the query string."""
    if not query:
        return 0
    return sum(1 for component in query.split("&") if component)


def extract_url_features(url: str) -> dict[str, int]:
    """Extract the documented 22 URL-only features in canonical order."""
    parsed = parse_url_safely(url)
    raw = parsed.raw_url
    lowered_url = raw.lower()
    normalized_host = parsed.hostname.rstrip(".")

    count_digits = sum(1 for ch in raw if ch.isascii() and ch.isdigit())
    count_letters = sum(1 for ch in raw if ch.isascii() and ch.isalpha())
    count_special_chars = sum(1 for ch in raw if not ch.isalnum())

    features: dict[str, int] = {
        "url_length": len(raw),
        "hostname_length": len(parsed.hostname),
        "path_length": len(parsed.path),
        "query_length": len(parsed.query),
        "count_dots": raw.count("."),
        "count_hyphens": raw.count("-"),
        "count_at": raw.count("@"),
        "count_question": raw.count("?"),
        "count_equals": raw.count("="),
        "count_underscores": raw.count("_"),
        "count_percent": raw.count("%"),
        "count_slash": raw.count("/"),
        "count_digits": count_digits,
        "count_letters": count_letters,
        "count_special_chars": count_special_chars,
        "has_https": 1 if parsed.scheme == "https" else 0,
        "has_ip_address": _is_ip_address(normalized_host),
        "subdomain_count": _count_subdomains(normalized_host),
        "has_url_shortener": 1 if normalized_host in URL_SHORTENERS else 0,
        "has_suspicious_keyword": 1
        if any(keyword in lowered_url for keyword in SUSPICIOUS_KEYWORDS)
        else 0,
        "has_port": parsed.has_port,
        "count_query_parameters": _count_query_parameters(parsed.query),
    }
    return features


def extract_url_feature_vector(url: str) -> list[int]:
    """Return the 22 extracted feature values in FEATURE_NAMES order."""
    feature_map = extract_url_features(url)
    return [feature_map[name] for name in FEATURE_NAMES]


def extract_features_batch(urls: Iterable[str]) -> list[list[int]]:
    """Extract 22-element feature vectors for an iterable of URLs."""
    return [extract_url_feature_vector(url) for url in urls]
