"""Unit tests for CSV loading, validation, deduplication, and label mapping."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from phishguard.data import (
    LABEL_LEGITIMATE,
    LABEL_PHISHING,
    load_url_dataset,
    map_numeric_label,
)


class TestLabelMapping(unittest.TestCase):
    def test_phiusiil_one_is_legitimate_mapping(self) -> None:
        self.assertEqual(map_numeric_label("1", "one-is-legitimate"), LABEL_LEGITIMATE)
        self.assertEqual(map_numeric_label(1, "one-is-legitimate"), LABEL_LEGITIMATE)
        self.assertEqual(map_numeric_label("0", "one-is-legitimate"), LABEL_PHISHING)
        self.assertEqual(map_numeric_label(0, "one-is-legitimate"), LABEL_PHISHING)

    def test_one_is_phishing_mapping(self) -> None:
        self.assertEqual(map_numeric_label("1", "one-is-phishing"), LABEL_PHISHING)
        self.assertEqual(map_numeric_label("0", "one-is-phishing"), LABEL_LEGITIMATE)

    def test_invalid_label_or_convention_raises(self) -> None:
        with self.assertRaises(ValueError):
            map_numeric_label("2", "one-is-legitimate")
        with self.assertRaises(ValueError):
            map_numeric_label("phishing", "one-is-legitimate")
        with self.assertRaises(ValueError):
            map_numeric_label(True, "one-is-legitimate")
        with self.assertRaises(ValueError):
            map_numeric_label("1", "invalid-convention")  # type: ignore[arg-type]


class TestLoadUrlDataset(unittest.TestCase):
    def _write_temp_csv(self, content: str, encoding: str = "utf-8-sig") -> Path:
        tmp = tempfile.NamedTemporaryFile(
            mode="w", suffix=".csv", encoding=encoding, newline="", delete=False
        )
        tmp.write(content)
        tmp.close()
        self.addCleanup(lambda p=Path(tmp.name): p.unlink(missing_ok=True))
        return Path(tmp.name)

    def test_bom_dedup_trimming_missing_and_ignores_other_columns(self) -> None:
        csv_text = (
            "FILENAME,URL,IsHTTPS,Title,label\n"
            "a.txt,  https://legit.example/  ,0,Ignored,1\n"
            "b.txt,https://legit.example/,0,IgnoredDup,1\n"
            "c.txt,http://phish.example/login,1,Ignored,0\n"
            "d.txt,,1,MissingURL,0\n"
            "e.txt,http://missinglabel.example/,1,MissingLabel,NaN\n"
        )
        csv_path = self._write_temp_csv(csv_text)

        dataset = load_url_dataset(
            csv_path,
            url_column="URL",
            label_column="label",
            numeric_label_convention="one-is-legitimate",
        )

        self.assertEqual(
            dataset.urls,
            ["https://legit.example/", "http://phish.example/login"],
        )
        self.assertEqual(dataset.labels, [LABEL_LEGITIMATE, LABEL_PHISHING])
        self.assertEqual(dataset.summary.total_columns_in_csv, 5)
        self.assertEqual(dataset.summary.ignored_columns_count, 3)
        self.assertEqual(dataset.summary.raw_rows, 5)
        self.assertEqual(dataset.summary.missing_rows_dropped, 2)
        self.assertEqual(dataset.summary.duplicate_urls_dropped, 1)
        self.assertEqual(dataset.summary.clean_rows, 2)
        self.assertEqual(dataset.summary.legitimate_count, 1)
        self.assertEqual(dataset.summary.phishing_count, 1)

    def test_missing_required_column_raises(self) -> None:
        csv_path = self._write_temp_csv("link,target\nhttps://a.com,1\n")
        with self.assertRaises(ValueError):
            load_url_dataset(csv_path, url_column="URL", label_column="label")

    def test_conflicting_duplicate_can_fail_when_requested(self) -> None:
        csv_path = self._write_temp_csv(
            "URL,label\nhttps://dup.example/,1\nhttps://dup.example/,0\n"
        )
        dataset = load_url_dataset(csv_path, fail_on_label_conflict=False)
        self.assertEqual(dataset.summary.conflicting_duplicate_urls, 1)
        self.assertEqual(dataset.labels, [LABEL_LEGITIMATE])

        with self.assertRaises(ValueError):
            load_url_dataset(csv_path, fail_on_label_conflict=True)


if __name__ == "__main__":
    unittest.main()
