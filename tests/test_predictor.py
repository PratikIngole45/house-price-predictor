"""Unit tests for the house price predictor pipeline."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from house_price_predictor import (
    DEFAULT_DATA_PATH,
    build_pipeline,
    evaluate_model,
    load_data,
    run_pipeline,
    split_features_target,
)


class TestHousePricePredictor(unittest.TestCase):
    """Verify data loading, preprocessing, training, and evaluation."""

    def test_load_data_valid(self) -> None:
        df = load_data(DEFAULT_DATA_PATH)
        self.assertGreater(len(df), 0)
        self.assertIn("price", df.columns)

    def test_load_data_missing_file(self) -> None:
        with self.assertRaises(FileNotFoundError):
            load_data("non_existent_file.csv")

    def test_pipeline_handles_missing_values_and_predicts(self) -> None:
        df = load_data(DEFAULT_DATA_PATH)
        X, y = split_features_target(df)
        numeric_cols = X.select_dtypes(include="number").columns.tolist()
        cat_cols = X.select_dtypes(exclude="number").columns.tolist()

        model = build_pipeline(numeric_cols, cat_cols)
        model.fit(X, y)
        metrics, preds = evaluate_model(model, X, y)

        self.assertEqual(len(preds), len(y))
        self.assertGreater(metrics["rmse"], 0.0)
        self.assertGreater(metrics["r2"], 0.85)

    def test_run_pipeline_creates_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            results = run_pipeline(DEFAULT_DATA_PATH, output_dir=tmp_dir)
            self.assertIn("metrics", results)
            self.assertGreater(results["metrics"]["rmse"], 0.0)
            self.assertTrue((Path(tmp_dir) / "metrics.json").exists())
            self.assertTrue((Path(tmp_dir) / "model_evaluation.png").exists())


if __name__ == "__main__":
    unittest.main()
