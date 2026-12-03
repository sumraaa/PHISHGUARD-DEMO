"""Unit, security, parity, and integration tests for the PHISHGUARD Flask app."""

from __future__ import annotations

import json
import re
import tempfile
import unittest
from html import escape
from pathlib import Path
from unittest.mock import patch

from app import create_app
from phishguard.features import extract_url_features, parse_url_safely


class _PredictOnlyStub:
    """Estimator stub exposing predict() without predict_proba()."""

    def predict(self, X):
        return [1]


class TestFlaskAppWithTrainedModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = create_app(models_dir="outputs/models")
        cls.client = cls.app.test_client()

    def test_scanner_landing_navigation_and_controls(self) -> None:
        fresh_client = self.app.test_client()
        resp = fresh_client.get("/")
        self.assertEqual(resp.status_code, 200)
        html = resp.get_data(as_text=True)

        # Navigation is strictly Scanner | Research (no Analysis tab, no old tabs)
        self.assertIn("Scanner", html)
        self.assertIn("Research", html)
        self.assertNotIn(">URL Analysis<", html)
        self.assertNotIn("Model Dashboard", html)
        self.assertNotIn("What Makes It Different", html)

        # Plain-language Scanner controls and retention/Clear hooks
        self.assertIn("Paste a URL or hostname to check", html)
        self.assertIn('id="clear-btn"', html)
        self.assertIn("scanner.js", html)
        self.assertIn("Decision Tree", html)
        self.assertIn("Random Forest", html)
        self.assertIn("XGBoost", html)
        self.assertNotIn("Research Prototype Notice", html)

        # Security headers
        self.assertIn("default-src 'self'", resp.headers.get("Content-Security-Policy", ""))
        self.assertEqual(resp.headers.get("Referrer-Policy"), "no-referrer")

    def test_post_all_models_and_analysis_return_flow(self) -> None:
        flow_client = self.app.test_client()
        self.assertEqual(flow_client.get("/analysis").status_code, 302)

        for model_key, display_name in (
            ("decision_tree", "Decision Tree"),
            ("random_forest", "Random Forest"),
            ("xgboost", "XGBoost"),
        ):
            target_url = "http://192.168.0.58/login/verify?account=1"
            resp = flow_client.post(
                "/",
                data={"url": target_url, "model": model_key},
            )
            self.assertEqual(resp.status_code, 200)
            html = resp.get_data(as_text=True)

            self.assertIn("Likely phishing", html)
            self.assertIn(display_name, html)
            self.assertIn("Model output probabilities", html)
            self.assertIn("Phishing model output", html)
            self.assertIn("Legitimate model output", html)
            self.assertIn("URL signals the model used", html)
            self.assertIn("What the model looked at (22 URL-only features)", html)
            self.assertIn("Check another URL", html)
            self.assertIn('id="analysis-model-select"', html)
            self.assertIn('href="/"', html)
            self.assertIn('href="/research"', html)

            # URL rendered as plain text, never inside an anchor tag
            self.assertIn(f'<code id="submitted-url-text" class="url-readout">{target_url}</code>', html)
            self.assertNotIn(f'href="{target_url}"', html)
            self.assertNotIn("REAL-TIME URL ANALYSIS", html)

            # Actionable phishing guidance without claiming safety
            self.assertIn("Do not enter passwords", html)
            self.assertLess(html.index("Check another URL"), html.index("What the model looked at"))

        # /analysis renders last scan in session
        saved_resp = flow_client.get("/analysis")
        self.assertEqual(saved_resp.status_code, 200)
        self.assertIn("Likely phishing", saved_resp.get_data(as_text=True))

    def test_all_three_models_on_valid_sample_and_model_switching(self) -> None:
        sample_url = "https://www.python.org"
        flow_client = self.app.test_client()

        first = flow_client.post("/", data={"url": sample_url, "model": "decision_tree"})
        self.assertEqual(first.status_code, 200)
        first_html = first.get_data(as_text=True)
        self.assertIn("Decision Tree", first_html)
        self.assertIn("Likely legitimate", first_html)
        self.assertIn("inputs the model considered", first_html)
        self.assertIn("does not prove a destination is safe or unsafe", first_html)
        self.assertIn("analysis.js", first_html)

        # Switch models in-place on /analysis via JSON (fetch flow) and verify probabilities update
        dt_json = flow_client.post(
            "/analysis",
            json={"url": sample_url, "model": "decision_tree"},
        ).get_json()
        rf_resp = flow_client.post(
            "/analysis",
            json={"url": sample_url, "model": "random_forest"},
        )
        self.assertEqual(rf_resp.status_code, 200)
        rf_json = rf_resp.get_json()
        self.assertEqual(rf_json["url"], sample_url)
        self.assertEqual(rf_json["model_key"], "random_forest")
        self.assertEqual(rf_json["model_name"], "Random Forest")
        self.assertNotEqual(
            rf_json["probabilities"]["phishing"],
            dt_json["probabilities"]["phishing"],
        )

        # Reloading GET /analysis reflects switched model
        after_rf = flow_client.get("/analysis")
        self.assertEqual(after_rf.status_code, 200)
        self.assertIn("URL check result · Random Forest", after_rf.get_data(as_text=True))

        # Switch via HTML form fallback to XGBoost
        xgb_html_resp = flow_client.post(
            "/analysis",
            data={"url": sample_url, "model": "xgboost"},
        )
        self.assertEqual(xgb_html_resp.status_code, 200)
        xgb_html = xgb_html_resp.get_data(as_text=True)
        self.assertIn("URL check result · XGBoost", xgb_html)
        self.assertIn(f'<code id="submitted-url-text" class="url-readout">{sample_url}</code>', xgb_html)

    def test_url_profile_and_feature_stats_match_shared_extractor(self) -> None:
        diverse_urls = [
            "https://www.python.org",
            "https://auth.sub1.sub2.example-portal.org/accounts/verify_step2?id=42&next=%2Fhome&token=abc-123",
            "  http://login.example.net:8080/signin?user=99&mode=a  ",
            "http://192.168.0.58/login/verify?account=1",
        ]

        for raw_url in diverse_urls:
            expected_parsed = parse_url_safely(raw_url)
            expected_feats = extract_url_features(raw_url)
            url_len = expected_feats["url_length"]
            expected_digit_ratio = round((expected_feats["count_digits"] / url_len) * 100.0, 2)
            expected_special_ratio = round((expected_feats["count_special_chars"] / url_len) * 100.0, 2)

            api_resp = self.client.post("/api/predict", json={"url": raw_url, "model": "xgboost"})
            self.assertEqual(api_resp.status_code, 200)
            payload = api_resp.get_json()

            self.assertEqual(payload["features"], expected_feats)

            profile = payload["url_profile"]
            self.assertEqual(profile["normalized_url"], expected_parsed.raw_url)
            self.assertEqual(profile["scheme"], expected_parsed.scheme)
            self.assertEqual(profile["hostname"], expected_parsed.hostname)
            self.assertEqual(profile["path"], expected_parsed.path)
            self.assertEqual(
                profile["query_parameter_count"],
                expected_feats["count_query_parameters"],
            )
            self.assertEqual(profile["url_length"], expected_feats["url_length"])

            stats = payload["feature_stats"]
            self.assertEqual(stats["url_length"], url_len)
            self.assertEqual(stats["digit_ratio_pct"], expected_digit_ratio)
            self.assertEqual(stats["special_ratio_pct"], expected_special_ratio)
            self.assertEqual(
                stats["segments"]["host_len"], expected_feats["hostname_length"]
            )
            self.assertEqual(
                stats["segments"]["path_len"], expected_feats["path_length"]
            )
            self.assertEqual(
                stats["segments"]["query_len"], expected_feats["query_length"]
            )
            count_by_key = {item["key"]: item for item in stats["count_items"]}
            self.assertEqual(
                count_by_key["subdomain_count"]["value"],
                expected_feats["subdomain_count"],
            )
            self.assertEqual(
                count_by_key["count_query_parameters"]["value"],
                expected_feats["count_query_parameters"],
            )

            html_resp = self.client.post("/", data={"url": raw_url, "model": "xgboost"})
            self.assertEqual(html_resp.status_code, 200)
            html = html_resp.get_data(as_text=True)

            self.assertIn("URL profile", html)
            self.assertIn("URL features used by the model", html)
            self.assertIn(
                "not a safety score or standalone explanation for the verdict", html
            )
            self.assertIn(
                f'<code id="profile-normalized-url" class="url-readout">{escape(expected_parsed.raw_url, quote=True)}</code>',
                html,
            )
            self.assertIn(f'<dd id="profile-scheme">{escape(expected_parsed.scheme, quote=True)}</dd>', html)
            self.assertIn(
                f'<code id="profile-hostname" class="url-readout">{escape(expected_parsed.hostname, quote=True)}</code>',
                html,
            )
            expected_path_display = expected_parsed.path if expected_parsed.path else "(none)"
            self.assertIn(
                f'<code id="profile-path" class="url-readout">{escape(expected_path_display, quote=True)}</code>',
                html,
            )
            self.assertIn(
                f'<dd id="profile-query-count">{expected_feats["count_query_parameters"]}</dd>',
                html,
            )
            self.assertIn(f'<dd id="profile-url-length">{url_len} chars</dd>', html)
            self.assertIn(
                f"{expected_digit_ratio:.1f}% ({expected_feats['count_digits']} / {url_len})",
                html,
            )
            self.assertIn(
                f"{expected_special_ratio:.1f}% ({expected_feats['count_special_chars']} / {url_len})",
                html,
            )
            self.assertNotIn("normal URL", html)

    def test_bare_and_www_hostnames_normalize_to_https_and_preserve_input(self) -> None:
        cases = [
            ("example.com", "https://example.com", 1),
            ("www.example.com", "https://www.example.com", 1),
            ("  www.example.com  ", "https://www.example.com", 1),
            ("www.python.org/doc?q=1", "https://www.python.org/doc?q=1", 1),
            ("http://example.com", "http://example.com", 0),
            ("https://www.example.com", "https://www.example.com", 1),
        ]

        for raw_input, expected_normalized, expected_has_https in cases:
            expected_feats = extract_url_features(expected_normalized)
            self.assertEqual(expected_feats["has_https"], expected_has_https)

            api_resp = self.client.post(
                "/api/predict", json={"url": raw_input, "model": "xgboost"}
            )
            self.assertEqual(api_resp.status_code, 200, f"Expected 200 for {raw_input!r}")
            api_json = api_resp.get_json()
            self.assertEqual(api_json["url"], expected_normalized)
            self.assertEqual(api_json["submitted_url"], raw_input)
            self.assertEqual(api_json["features"], expected_feats)
            self.assertEqual(api_json["url_profile"]["normalized_url"], expected_normalized)
            self.assertEqual(
                api_json["url_profile"]["scheme"],
                "http" if expected_has_https == 0 else "https",
            )

            flow_client = self.app.test_client()
            html_resp = flow_client.post("/", data={"url": raw_input, "model": "xgboost"})
            self.assertEqual(html_resp.status_code, 200, f"Expected HTML 200 for {raw_input!r}")
            html = html_resp.get_data(as_text=True)
            escaped_raw = escape(raw_input, quote=True)
            self.assertIn(f'<code id="submitted-url-text" class="url-readout">{escaped_raw}</code>', html)
            self.assertIn(f'id="analysis-url-hidden" name="url" value="{escaped_raw}"', html)
            self.assertIn(
                f'<code id="profile-normalized-url" class="url-readout">{escape(expected_normalized, quote=True)}</code>',
                html,
            )

            # In-place model switch preserves exact entered text and normalized URL
            switch_resp = flow_client.post(
                "/analysis",
                json={"url": raw_input, "model": "decision_tree"},
            )
            self.assertEqual(switch_resp.status_code, 200)
            switch_json = switch_resp.get_json()
            self.assertEqual(switch_json["submitted_url"], raw_input)
            self.assertEqual(switch_json["url"], expected_normalized)
            self.assertEqual(switch_json["features"], expected_feats)

    def test_invalid_urls_never_invoke_prediction_and_preserve_input(self) -> None:
        invalid_urls = [
            "",
            "   ",
            "example",
            "localhost",
            "example.c",
            "example.123",
            ".example.com",
            "example.com.",
            "alice@example.com",
            "custom:foo",
            "//example.com/path",
            "://example.com/path",
            "ftp://example.com/file",
            "javascript:alert(1)",
            "data:text/plain,hello",
            "http:/example.com",
            "https://",
            "https:///path",
            "https://:8080/path",
            "https://user@/path",
            "https://example.com/has space",
            "example.com/has space",
            "https://example.com\npath",
            "https://example.com:abc/path",
            "example.com:abc/path",
            "https://example.com:99999/path",
            "https://example.com:0/path",
            "https://example.com:/path",
            "http://[::1/bad",
            "http://999.1.1.1/login",
            "999.1.1.1/login",
            "http://192.168.1/login",
            "https://bad..example.com",
            "bad..example.com",
            "https://-bad.example.com",
            "-bad.example.com",
            "https://bad$host.example.com",
            "bad$host.example.com",
        ]

        with patch("app._predict_url") as mock_predict:
            for bad_url in invalid_urls:
                resp = self.client.post("/", data={"url": bad_url, "model": "xgboost"})
                self.assertEqual(resp.status_code, 400, f"Expected 400 for {bad_url!r}")
                html = resp.get_data(as_text=True)
                self.assertIn('id="url-error"', html)
                if "\n" not in bad_url:
                    self.assertIn(f'value="{escape(bad_url, quote=True)}"', html)

                api_resp = self.client.post(
                    "/api/predict", json={"url": bad_url, "model": "xgboost"}
                )
                self.assertEqual(api_resp.status_code, 400, f"Expected API 400 for {bad_url!r}")

                analysis_resp = self.client.post(
                    "/analysis", json={"url": bad_url, "model": "xgboost"}
                )
                self.assertEqual(analysis_resp.status_code, 400, f"Expected /analysis 400 for {bad_url!r}")

            mock_predict.assert_not_called()

    def test_probability_omitted_when_backend_omits_predict_proba(self) -> None:
        temp_app = create_app(models_dir="outputs/models")
        temp_app.config["ARTIFACTS"].models["stub_model"] = _PredictOnlyStub()
        temp_app.config["ARTIFACTS"].model_labels["stub_model"] = "Stub Classifier"
        client = temp_app.test_client()

        resp = client.post("/", data={"url": "https://www.python.org", "model": "stub_model"})
        self.assertEqual(resp.status_code, 200)
        html = resp.get_data(as_text=True)
        self.assertIn("Likely phishing", html)
        self.assertIn("Stub Classifier", html)
        self.assertIn("did not return class probability estimates", html)
        self.assertIn('id="prob-visual-container" hidden', html)
        self.assertNotIn("0.00%", html)

    def test_failure_cases_preserve_raw_input_and_show_error(self) -> None:
        # Empty input
        empty_resp = self.client.post("/", data={"url": "", "model": "xgboost"})
        self.assertEqual(empty_resp.status_code, 400)
        empty_html = empty_resp.get_data(as_text=True)
        self.assertIn("non-empty URL", empty_html)
        self.assertIn('aria-live="polite"', empty_html)

        # Whitespace-only preserves exact whitespace in value attribute
        ws_resp = self.client.post("/", data={"url": "   ", "model": "xgboost"})
        self.assertEqual(ws_resp.status_code, 400)
        self.assertIn('value="   "', ws_resp.get_data(as_text=True))

        # Control/newline malformed URL preserves input
        ctrl_resp = self.client.post(
            "/", data={"url": "https://example.com\npath", "model": "xgboost"}
        )
        self.assertEqual(ctrl_resp.status_code, 400)
        self.assertIn("control or newline", ctrl_resp.get_data(as_text=True))

        # Ensure Scanner returns expected controls
        get_html = self.client.get("/").get_data(as_text=True)
        self.assertIn("Paste a URL or hostname to check", get_html)

        # Over-length URL preserves input
        over_url = "https://example.com/" + ("a" * 4100)
        over_resp = self.client.post("/", data={"url": over_url, "model": "xgboost"})
        self.assertEqual(over_resp.status_code, 400)
        over_html = over_resp.get_data(as_text=True)
        self.assertIn("maximum supported length", over_html)
        self.assertIn(f'value="{over_url}"', over_html)

        # Unknown model
        bad_model_resp = self.client.post(
            "/", data={"url": "https://example.com", "model": "unknown_model"}
        )
        self.assertEqual(bad_model_resp.status_code, 400)
        bad_html = bad_model_resp.get_data(as_text=True)
        self.assertIn("not available", bad_html)
        self.assertIn('value="https://example.com"', bad_html)

        # Mocked predictor exception preserves input and shows inline error
        with patch("app._predict_url", side_effect=RuntimeError("boom")):
            fail_resp = self.client.post(
                "/", data={"url": "https://www.python.org", "model": "xgboost"}
            )
            self.assertEqual(fail_resp.status_code, 500)
            fail_html = fail_resp.get_data(as_text=True)
            self.assertIn("Prediction failed", fail_html)
            self.assertIn('value="https://www.python.org"', fail_html)

    def test_redirects_and_research_page_matches_outputs(self) -> None:
        dash_redir = self.client.get("/dashboard")
        self.assertEqual(dash_redir.status_code, 302)
        self.assertTrue(dash_redir.location.endswith("/research"))

        diff_redir = self.client.get("/different")
        self.assertEqual(diff_redir.status_code, 302)
        self.assertTrue(diff_redir.location.endswith("/research#method"))

        res_resp = self.client.get("/research")
        self.assertEqual(res_resp.status_code, 200)
        html = res_resp.get_data(as_text=True)
        self.assertIn("47,074 URLs from a stratified random 80:20 split", html)
        self.assertIn("Not live threat intelligence", html)
        self.assertIn("leads held-out accuracy", html)
        self.assertIn("lowest false-positive rate", html)
        self.assertIn("dashboard.js", html)

        expected = json.loads(
            Path("outputs/model_comparison.json").read_text(encoding="utf-8")
        )
        for row in expected:
            self.assertIn(row["Model"], html)
            self.assertIn(f"{row['Accuracy']:.6f}", html)
            self.assertIn(f"{row['ROC-AUC']:.6f}", html)
            self.assertIn(f"{row['TN']:,}", html)

    def test_security_xss_escaping_and_no_external_assets(self) -> None:
        xss_url = 'https://evil.example/?q=<script>alert("xss")</script>&a=\'1\''
        ok_resp = self.client.post("/", data={"url": xss_url, "model": "xgboost"})
        self.assertEqual(ok_resp.status_code, 200)
        ok_html = ok_resp.get_data(as_text=True)
        self.assertNotIn('<script>alert("xss")</script>', ok_html)
        self.assertIn("&lt;script&gt;alert(&#34;xss&#34;)&lt;/script&gt;", ok_html)
        self.assertNotIn("href=\"https://evil.example", ok_html)

        # Error path also escapes quotes & script tags in input value
        ctrl_xss = 'https://evil.example/\n<script>"quote"'
        err_resp = self.client.post("/", data={"url": ctrl_xss, "model": "xgboost"})
        self.assertEqual(err_resp.status_code, 400)
        err_html = err_resp.get_data(as_text=True)
        self.assertNotIn("<script>", err_html.split("<body>", 1)[1])
        self.assertIn("&lt;script&gt;", err_html)

        # No external asset URLs in link/script/img tags across all pages
        for route in ("/", "/research"):
            page = self.client.get(route).get_data(as_text=True)
            asset_refs = re.findall(r'(?:src|href)=["\'](https?:)?//[^"\']+["\']', page, re.IGNORECASE)
            self.assertEqual(asset_refs, [], f"External asset reference found on {route}: {asset_refs}")

    def test_phishing_and_legitimate_classification_across_all_models(self) -> None:
        legit_urls = [
            "https://www.python.org",
            "https://www.example.com",
            "https://www.github.com",
            "https://www.wikipedia.org",
        ]
        phish_urls = [
            "http://192.168.0.58/login/verify?account=1",
            "https://203.0.113.5/example-demo",
            "https://bit.ly/3xYzDemo",
            "http://secure-banking-update.example.com/password/confirm",
            "https://s.amazenru-jp.com",
            "service-mitld.firebaseapp.com",
            "https://fake-bank-auth.herokuapp.com",
            "https://evil-phish-site.blogspot.com",
            "https://briderflitgal.telengalibandre.repl.co",
            "https://optus19.godaddysites.com",
            "paypa1.com",
        ]

        for model_key in ("decision_tree", "random_forest", "xgboost"):
            for legit_url in legit_urls:
                resp = self.client.post("/api/predict", json={"url": legit_url, "model": model_key})
                self.assertEqual(resp.status_code, 200)
                payload = resp.get_json()
                self.assertEqual(
                    payload["prediction"],
                    "Legitimate",
                    f"{model_key} misclassified legit {legit_url}: {payload['probabilities']}",
                )
                self.assertEqual(payload["predicted_class"], 0)
                self.assertFalse(payload["is_phishing"])

            for phish_url in phish_urls:
                resp = self.client.post("/api/predict", json={"url": phish_url, "model": model_key})
                self.assertEqual(resp.status_code, 200)
                payload = resp.get_json()
                self.assertEqual(
                    payload["prediction"],
                    "Phishing",
                    f"{model_key} missed phishing {phish_url}: {payload['probabilities']}",
                )
                self.assertEqual(payload["predicted_class"], 1)
                self.assertTrue(payload["is_phishing"])

    def test_outputs_plot_route_allowlist(self) -> None:
        ok_resp = self.client.get("/outputs/confusion_matrix_xgboost.png")
        self.assertEqual(ok_resp.status_code, 200)
        ok_resp.close()

        bad_resp = self.client.get("/outputs/metadata.json")
        self.assertEqual(bad_resp.status_code, 404)

    def test_api_predict_results_and_health_endpoints(self) -> None:
        health = self.client.get("/health")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.get_json()["status"], "ok")

        pred = self.client.post(
            "/api/predict",
            json={"url": "https://www.python.org/doc/", "model": "xgboost"},
        )
        self.assertEqual(pred.status_code, 200)
        payload = pred.get_json()
        self.assertEqual(len(payload["features"]), 22)

        results_resp = self.client.get("/api/results")
        self.assertEqual(results_resp.status_code, 200)
        results_json = results_resp.get_json()
        self.assertTrue(results_json["has_comparison"])
        expected = json.loads(
            Path("outputs/model_comparison.json").read_text(encoding="utf-8")
        )
        self.assertEqual(results_json["comparison_rows"], expected)


class TestFlaskAppMissingOrInvalidArtifacts(unittest.TestCase):
    def test_missing_models_dir_degrades_gracefully(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            missing_dir = Path(tmpdir) / "does_not_exist"
            app = create_app(models_dir=missing_dir)
            client = app.test_client()

            get_resp = client.get("/")
            self.assertEqual(get_resp.status_code, 200)
            self.assertIn("Model metadata not found", get_resp.get_data(as_text=True))

            res_resp = client.get("/research")
            self.assertEqual(res_resp.status_code, 200)
            res_html = res_resp.get_data(as_text=True)
            self.assertIn("Held-out test outputs have not been generated yet", res_html)
            self.assertIn("train_models.py", res_html)

            post_resp = client.post("/", data={"url": "https://example.com", "model": "xgboost"})
            self.assertEqual(post_resp.status_code, 503)

            api_resp = client.post(
                "/api/predict",
                json={"url": "https://example.com", "model": "xgboost"},
            )
            self.assertEqual(api_resp.status_code, 503)

            health_resp = client.get("/health")
            self.assertEqual(health_resp.status_code, 503)

            results_resp = client.get("/api/results")
            self.assertEqual(results_resp.status_code, 200)
            self.assertFalse(results_resp.get_json()["has_comparison"])

    def test_feature_order_mismatch_handled_gracefully(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            bad_dir = Path(tmpdir)
            (bad_dir / "metadata.json").write_text(
                json.dumps({"feature_names": ["wrong_feature"], "models": {}}),
                encoding="utf-8",
            )
            app = create_app(models_dir=bad_dir)
            client = app.test_client()

            resp = client.get("/")
            self.assertEqual(resp.status_code, 200)
            self.assertIn("do not match", resp.get_data(as_text=True))


if __name__ == "__main__":
    unittest.main()
