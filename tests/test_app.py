"""Unit and integration tests for the PHISHGUARD Flask application."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from app import create_app


class TestFlaskAppWithTrainedModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = create_app(models_dir="outputs/models")
        cls.client = cls.app.test_client()

    def test_get_index_renders_models_and_disclaimer(self) -> None:
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        html = resp.get_data(as_text=True)
        self.assertIn("PHISHGUARD", html)
        self.assertIn("Decision Tree", html)
        self.assertIn("Random Forest", html)
        self.assertIn("XGBoost", html)
        self.assertIn("Analysis", html)
        self.assertIn("Statistical Analysis", html)
        self.assertIn("What Makes It Different", html)
        self.assertIn("Held-Out Test Statistical Analysis", html)
        self.assertNotIn("How It Works", html)
        self.assertNotIn("How the Models Were Trained", html)
        self.assertIn("dashboard.js", html)
        self.assertIn("not a guarantee of safety", html)

    def test_post_form_prediction_probabilities_and_explanation(self) -> None:
        for model_key in ("decision_tree", "random_forest", "xgboost"):
            resp = self.client.post(
                "/",
                data={
                    "url": "http://192.168.1.50/login/verify?account=1",
                    "model": model_key,
                },
            )
            self.assertEqual(resp.status_code, 200)
            html = resp.get_data(as_text=True)
            self.assertIn("Real-Time URL Analysis", html)
            self.assertIn("Phishing (Class 1)", html)
            self.assertIn("Legitimate (Class 0)", html)
            self.assertIn("URL-Derived Signals", html)
            self.assertIn("Hostname is an IP address", html)
            self.assertLess(
                html.index("Real-Time URL Analysis"),
                html.index("Held-Out Test Statistical Analysis"),
            )

    def test_outputs_plot_route_allowlist(self) -> None:
        ok_resp = self.client.get("/outputs/confusion_matrix_xgboost.png")
        self.assertEqual(ok_resp.status_code, 200)
        ok_resp.close()

        bad_resp = self.client.get("/outputs/metadata.json")
        self.assertEqual(bad_resp.status_code, 404)

    def test_invalid_form_inputs_handled_gracefully(self) -> None:
        empty_resp = self.client.post("/", data={"url": "   ", "model": "xgboost"})
        self.assertEqual(empty_resp.status_code, 400)
        self.assertIn("non-empty URL", empty_resp.get_data(as_text=True))

        ctrl_resp = self.client.post(
            "/", data={"url": "https://example.com\npath", "model": "xgboost"}
        )
        self.assertEqual(ctrl_resp.status_code, 400)
        self.assertIn("control or newline", ctrl_resp.get_data(as_text=True))

        bad_model_resp = self.client.post(
            "/", data={"url": "https://example.com", "model": "unknown_model"}
        )
        self.assertEqual(bad_model_resp.status_code, 400)
        self.assertIn("not available", bad_model_resp.get_data(as_text=True))

    def test_api_predict_and_health_endpoints(self) -> None:
        health = self.client.get("/health")
        self.assertEqual(health.status_code, 200)
        health_data = health.get_json()
        self.assertEqual(health_data["status"], "ok")
        self.assertTrue(health_data["url_only"])

        pred = self.client.post(
            "/api/predict",
            json={"url": "https://www.python.org/doc/", "model": "xgboost"},
        )
        self.assertEqual(pred.status_code, 200)
        payload = pred.get_json()
        self.assertIn(payload["prediction"], ("Legitimate", "Phishing"))
        probs = payload["probabilities"]
        self.assertAlmostEqual(probs["legitimate"] + probs["phishing"], 1.0, places=4)
        self.assertEqual(len(payload["features"]), 22)
        self.assertIn("not a guarantee of safety", payload["disclaimer"])

        bad_json = self.client.post("/api/predict", json={"url": "", "model": "xgboost"})
        self.assertEqual(bad_json.status_code, 400)

    def test_api_results_matches_generated_outputs(self) -> None:
        resp = self.client.get("/api/results")
        self.assertEqual(resp.status_code, 200)
        payload = resp.get_json()
        self.assertTrue(payload["has_comparison"])
        self.assertEqual(payload["source_file"], "model_comparison.json")

        expected = json.loads(
            Path("outputs/model_comparison.json").read_text(encoding="utf-8")
        )
        self.assertEqual(payload["comparison_rows"], expected)
        self.assertEqual(payload["dataset_context"]["test_rows"], 47074)
        self.assertIn("random_forest", payload["feature_importances"])
        self.assertIn("xgboost", payload["feature_importances"])


class TestFlaskAppMissingOrInvalidArtifacts(unittest.TestCase):
    def test_missing_models_dir_degrades_gracefully(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            missing_dir = Path(tmpdir) / "does_not_exist"
            app = create_app(models_dir=missing_dir)
            client = app.test_client()

            get_resp = client.get("/")
            self.assertEqual(get_resp.status_code, 200)
            html = get_resp.get_data(as_text=True)
            self.assertIn("Model metadata not found", html)
            self.assertIn("Results not generated yet", html)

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
