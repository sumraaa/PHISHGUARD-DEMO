"""Unit tests for the reproducible training and evaluation pipeline."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from phishguard.features import FEATURE_NAMES
from train_models import run_training_pipeline


class TestTrainingPipeline(unittest.TestCase):
    def test_end_to_end_training_outputs_and_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            csv_path = root / "sample.csv"
            out_dir = root / "outputs"

            rows = [["URL", "label", "IgnoredCol"]]
            # PhiUSIIL convention: 1 = legitimate, 0 = phishing
            for idx in range(30):
                rows.append([f"https://legit{idx}.example.com/home", "1", "999"])
                rows.append(
                    [
                        f"http://192.168.1.{idx}/login/verify?token={idx}&ref=a",
                        "0",
                        "999",
                    ]
                )
            # Add duplicate URLs that should be removed before splitting
            rows.append(["https://legit0.example.com/home", "1", "999"])

            with csv_path.open("w", encoding="utf-8", newline="") as handle:
                csv.writer(handle).writerows(rows)

            results = run_training_pipeline(
                data_path=csv_path,
                url_column="URL",
                label_column="label",
                numeric_label_convention="one-is-legitimate",
                output_dir=out_dir,
                test_size=0.20,
                random_state=42,
            )

            self.assertEqual(len(results), 3)
            self.assertEqual(
                [r["Model"] for r in results],
                ["Decision Tree", "Random Forest", "XGBoost"],
            )
            for row in results:
                self.assertEqual(row["TN"] + row["FP"] + row["FN"] + row["TP"], 12)

            expected_files = [
                out_dir / "model_comparison.csv",
                out_dir / "model_comparison.json",
                out_dir / "confusion_matrix_decision_tree.png",
                out_dir / "confusion_matrix_random_forest.png",
                out_dir / "confusion_matrix_xgboost.png",
                out_dir / "performance_comparison.png",
                out_dir / "false_positive_rate.png",
                out_dir / "feature_importance_random_forest.png",
                out_dir / "feature_importance_xgboost.png",
                out_dir / "models" / "decision_tree.joblib",
                out_dir / "models" / "random_forest.joblib",
                out_dir / "models" / "xgboost.joblib",
                out_dir / "models" / "metadata.json",
            ]
            for file_path in expected_files:
                self.assertTrue(file_path.is_file(), f"Missing artifact: {file_path}")

            metadata = json.loads(
                (out_dir / "models" / "metadata.json").read_text(encoding="utf-8")
            )
            self.assertEqual(tuple(metadata["feature_names"]), FEATURE_NAMES)
            self.assertEqual(metadata["label_mapping"], {"0": "legitimate", "1": "phishing"})
            self.assertEqual(metadata["split"]["test_size"], 0.20)
            self.assertEqual(metadata["split"]["random_state"], 42)
            self.assertEqual(metadata["split"]["stratify"], True)
            self.assertEqual(metadata["split"]["train_rows"], 48)
            self.assertEqual(metadata["split"]["test_rows"], 12)
            self.assertEqual(metadata["dataset_summary"]["duplicate_urls_dropped"], 1)
            self.assertIn("scikit-learn", metadata["package_versions"])
            self.assertIn("xgboost", metadata["package_versions"])


if __name__ == "__main__":
    unittest.main()
