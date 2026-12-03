"""Unit tests for deterministic URL parsing and 22-feature extraction."""

from __future__ import annotations

import unittest

from phishguard.features import (
    FEATURE_NAMES,
    extract_features_batch,
    extract_url_feature_vector,
    extract_url_features,
    parse_url_safely,
)


class TestFeatureOrderAndStructure(unittest.TestCase):
    def test_feature_names_count_and_order(self) -> None:
        self.assertEqual(len(FEATURE_NAMES), 22)
        self.assertEqual(
            FEATURE_NAMES,
            (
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
            ),
        )

    def test_dict_keys_and_vector_match_exact_order(self) -> None:
        url = "https://sub.mail.example.com:8443/user_login/verify?next=home&token=1%202"
        feat_dict = extract_url_features(url)
        feat_vec = extract_url_feature_vector(url)

        self.assertEqual(tuple(feat_dict.keys()), FEATURE_NAMES)
        self.assertEqual(len(feat_vec), 22)
        self.assertEqual(feat_vec, [feat_dict[name] for name in FEATURE_NAMES])


class TestURLFeatureExtraction(unittest.TestCase):
    def test_https_subdomain_query_keywords(self) -> None:
        url = "https://auth.sub.bank-example.com:8443/account/verify_id?a=1&b=2&&"
        f = extract_url_features(url)

        self.assertEqual(f["url_length"], len(url))
        self.assertEqual(f["hostname_length"], len("auth.sub.bank-example.com"))
        self.assertEqual(f["path_length"], len("/account/verify_id"))
        self.assertEqual(f["query_length"], len("a=1&b=2&&"))
        self.assertEqual(f["count_dots"], 3)
        self.assertEqual(f["count_hyphens"], 1)
        self.assertEqual(f["count_at"], 0)
        self.assertEqual(f["count_question"], 1)
        self.assertEqual(f["count_equals"], 2)
        self.assertEqual(f["count_underscores"], 1)
        self.assertEqual(f["count_percent"], 0)
        self.assertEqual(f["count_slash"], 4)
        self.assertEqual(f["count_digits"], 6)  # 8,4,4,3,1,2
        self.assertEqual(f["has_https"], 1)
        self.assertEqual(f["has_ip_address"], 0)
        self.assertEqual(f["subdomain_count"], 2)  # 4 labels - 2
        self.assertEqual(f["has_url_shortener"], 0)
        self.assertEqual(f["has_suspicious_keyword"], 1)  # verify / account
        self.assertEqual(f["has_port"], 1)
        self.assertEqual(f["count_query_parameters"], 2)

    def test_ipv4_and_userinfo_characters(self) -> None:
        url = "http://user@192.168.1.10/reset%20pass?id=42"
        f = extract_url_features(url)

        self.assertEqual(f["hostname_length"], len("192.168.1.10"))
        self.assertEqual(f["count_at"], 1)
        self.assertEqual(f["count_percent"], 1)
        self.assertEqual(f["has_https"], 0)
        self.assertEqual(f["has_ip_address"], 1)
        self.assertEqual(f["subdomain_count"], 2)
        self.assertEqual(f["has_port"], 0)
        self.assertEqual(f["count_query_parameters"], 1)

    def test_ipv6_with_port(self) -> None:
        url = "https://[2001:db8::1]:443/signin"
        f = extract_url_features(url)

        self.assertEqual(f["hostname_length"], len("2001:db8::1"))
        self.assertEqual(f["has_https"], 1)
        self.assertEqual(f["has_ip_address"], 1)
        self.assertEqual(f["subdomain_count"], 0)
        self.assertEqual(f["has_port"], 1)
        self.assertEqual(f["has_suspicious_keyword"], 1)  # signin

    def test_url_shortener_matching(self) -> None:
        self.assertEqual(extract_url_features("https://bit.ly/3xYz")["has_url_shortener"], 1)
        self.assertEqual(extract_url_features("http://TINYURL.COM/abc")["has_url_shortener"], 1)
        self.assertEqual(extract_url_features("https://example.com/bit.ly")["has_url_shortener"], 0)

    def test_schemeless_and_whitespace_trimmed_determinism(self) -> None:
        url = "  example.com/Login?ref=1  "
        f = extract_url_features(url)
        self.assertEqual(f["url_length"], len("example.com/Login?ref=1"))
        self.assertEqual(f["hostname_length"], len("example.com"))
        self.assertEqual(f["path_length"], len("/Login"))
        self.assertEqual(f["query_length"], len("ref=1"))
        self.assertEqual(f["has_https"], 0)
        self.assertEqual(f["has_suspicious_keyword"], 1)
        self.assertEqual(f["count_query_parameters"], 1)

    def test_malformed_urls_are_deterministic_and_never_crash(self) -> None:
        malformed_cases = [
            "",
            "   ",
            "http://example.com:99999/badport?x=1",
            "http://example.com:notaport/abc",
            "http://example.com:/emptyport",
            "http://[::1/unclosed_ipv6?a=1",
            "http://bad]host/path",
            "http:///missing-host/path",
            "://broken-scheme/path",
        ]
        for case in malformed_cases:
            vec1 = extract_url_feature_vector(case)
            vec2 = extract_url_feature_vector(case)
            self.assertEqual(vec1, vec2)
            self.assertEqual(len(vec1), 22)
            self.assertTrue(all(isinstance(val, int) and val >= 0 for val in vec1))

        self.assertEqual(parse_url_safely("http://example.com:99999/a").has_port, 1)
        self.assertEqual(parse_url_safely("http://example.com:abc/a").has_port, 1)
        self.assertEqual(parse_url_safely("http://example.com:/a").has_port, 0)

    def test_non_string_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            extract_url_features(None)  # type: ignore[arg-type]

    def test_batch_extraction(self) -> None:
        urls = ["https://example.com", "http://bit.ly/test"]
        batch = extract_features_batch(urls)
        self.assertEqual(len(batch), 2)
        self.assertEqual(batch[0], extract_url_feature_vector(urls[0]))
        self.assertEqual(batch[1], extract_url_feature_vector(urls[1]))


if __name__ == "__main__":
    unittest.main()
