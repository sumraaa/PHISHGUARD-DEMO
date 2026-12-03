"""Unit, security, parity, and integration tests for the PHISHGUARD Flask app."""

from __future__ import annotations

import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app import create_app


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
        self.assertIn("Paste an HTTP or HTTPS link to check", html)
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

    def test_invalid_urls_never_invoke_prediction_and_preserve_input(self) -> None:
        invalid_urls = [
            "",
            "   ",
            "example.com",
            "www.python.org/doc",
            "//example.com/path",
            "ftp://example.com/file",
            "javascript:alert(1)",
            "data:text/plain,hello",
            "http:/example.com",
            "https://",
            "https:///path",
            "https://:8080/path",
            "https://user@/path",
            "https://example.com/has space",
            "https://example.com\npath",
            "https://example.com:abc/path",
            "https://example.com:99999/path",
            "https://example.com:0/path",
            "https://example.com:/path",
            "http://[::1/bad",
            "http://999.1.1.1/login",
            "http://192.168.1/login",
            "https://bad..example.com",
            "https://-bad.example.com",
            "https://bad$host.example.com",
        ]

        with patch("app._predict_url") as mock_predict:
            for bad_url in invalid_urls:
                resp = self.client.post("/", data={"url": bad_url, "model": "xgboost"})
                self.assertEqual(resp.status_code, 400, f"Expected 400 for {bad_url!r}")
                html = resp.get_data(as_text=True)
                self.assertIn('id="url-error"', html)
                if "\n" not in bad_url:
                    from html import escape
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

        # Wait: check Scanner landing HTML wording
        # Ensure Scanner returns expected controls
        get_html = self.client.get("/").get_data(as_text=True)
        self.assertIn("Paste an HTTP or HTTPS link to check", get_html)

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
        self.assertIn("XGBoost leads accuracy, F1-score, and ROC-AUC", html)
        self.assertIn("Decision Tree has the highest precision and lowest false-positive rate", html)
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

    def test_baseline_prediction_parity(self) -> None:
        baseline_path = Path("verification/baseline_predictions.json")
        if not baseline_path.is_file():
            self.skipTest("Baseline file not generated")

        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
        for entry in baseline:
            url = entry["url"]
            for model_key, expected in entry["results"].items():
                resp = self.client.post("/api/predict", json={"url": url, "model": model_key})
                self.assertEqual(resp.status_code, 200)
                actual = resp.get_json()
                self.assertEqual(actual["prediction"], expected["prediction"])
                self.assertEqual(actual["predicted_class"], expected["predicted_class"])
                self.assertAlmostEqual(
                    actual["probabilities"]["phishing"],
                    expected["probabilities"]["phishing"],
                    places=9,
                )
                self.assertAlmostEqual(
                    actual["probabilities"]["legitimate"],
                    expected["probabilities"]["legitimate"],
                    places=9,
                )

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
