"""House Price Predictor using Linear Regression and scikit-learn.

Implements the end-to-end workflow:
1. Load housing data from CSV.
2. Preprocess features (impute missing values, encode categoricals) and split train/test.
3. Train a scikit-learn LinearRegression model inside a Pipeline.
4. Predict on the test set and evaluate performance (RMSE, MAE, R^2).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


DEFAULT_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "housing_data.csv"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"


def load_data(csv_path: str | Path) -> pd.DataFrame:
    """Load housing dataset from a CSV file and validate its contents."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at: {path}")

    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"Dataset at {path} is empty.")
    if "price" not in df.columns:
        raise ValueError("Dataset must contain a 'price' target column.")
    return df


def split_features_target(
    df: pd.DataFrame, target_col: str = "price"
) -> tuple[pd.DataFrame, pd.Series]:
    """Separate feature matrix X and target vector y, dropping rows with missing target."""
    clean_df = df.dropna(subset=[target_col]).copy()
    X = clean_df.drop(columns=[target_col])
    y = clean_df[target_col]
    return X, y


def build_pipeline(
    numeric_features: list[str], categorical_features: list[str]
) -> Pipeline:
    """Create a preprocessing + LinearRegression scikit-learn Pipeline."""
    numeric_transformer = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median"))]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", drop="if_binary")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ],
        remainder="drop",
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", LinearRegression()),
        ]
    )


def evaluate_model(
    model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series
) -> tuple[dict[str, float], np.ndarray]:
    """Generate test predictions and compute RMSE, MAE, and R^2."""
    y_pred = model.predict(X_test)
    metrics = {
        "rmse": float(root_mean_squared_error(y_test, y_pred)),
        "mae": float(mean_absolute_error(y_test, y_pred)),
        "r2": float(r2_score(y_test, y_pred)),
    }
    return metrics, y_pred


def extract_coefficients(
    model: Pipeline, numeric_features: list[str], categorical_features: list[str]
) -> pd.DataFrame:
    """Extract learned LinearRegression coefficients with their feature names."""
    preprocessor: ColumnTransformer = model.named_steps["preprocessor"]
    regressor: LinearRegression = model.named_steps["regressor"]

    feature_names: list[str] = list(numeric_features)
    if categorical_features:
        cat_encoder: OneHotEncoder = preprocessor.named_transformers_["cat"].named_steps[
            "encoder"
        ]
        feature_names.extend(cat_encoder.get_feature_names_out(categorical_features))

    coef_df = pd.DataFrame(
        {
            "feature": feature_names,
            "coefficient": regressor.coef_,
            "abs_coefficient": np.abs(regressor.coef_),
        }
    ).sort_values("abs_coefficient", ascending=False)
    return coef_df.drop(columns=["abs_coefficient"]).reset_index(drop=True)


def save_diagnostic_plots(
    y_test: pd.Series, y_pred: np.ndarray, output_dir: str | Path
) -> Path:
    """Save Actual vs. Predicted and Residuals plots to the output directory."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_path = out_dir / "model_evaluation.png"

    residuals = y_test.to_numpy() - y_pred

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Actual vs Predicted
    axes[0].scatter(y_test, y_pred, alpha=0.65, edgecolors="k", linewidths=0.4)
    min_val = min(float(y_test.min()), float(y_pred.min()))
    max_val = max(float(y_test.max()), float(y_pred.max()))
    axes[0].plot([min_val, max_val], [min_val, max_val], "r--", lw=1.8, label="Ideal Fit")
    axes[0].set_title("Actual vs. Predicted House Prices")
    axes[0].set_xlabel("Actual Price ($)")
    axes[0].set_ylabel("Predicted Price ($)")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    # Residuals distribution
    axes[1].hist(residuals, bins=25, edgecolor="black", alpha=0.75)
    axes[1].axvline(0, color="red", linestyle="--", lw=1.8, label="Zero Error")
    axes[1].set_title("Test Set Residuals Distribution")
    axes[1].set_xlabel("Residual (Actual - Predicted) ($)")
    axes[1].set_ylabel("Frequency")
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    plt.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    return plot_path


def run_pipeline(
    csv_path: str | Path = DEFAULT_DATA_PATH,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, Any]:
    """Execute the full house price prediction workflow and return results."""
    df = load_data(csv_path)
    missing_summary = df.isna().sum().to_dict()

    X, y = split_features_target(df, target_col="price")
    numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=[np.number]).columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    model = build_pipeline(numeric_features, categorical_features)
    model.fit(X_train, y_train)

    metrics, y_pred = evaluate_model(model, X_test, y_test)
    coef_df = extract_coefficients(model, numeric_features, categorical_features)
    plot_path = save_diagnostic_plots(y_test, y_pred, output_dir)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_payload = {
        "dataset_rows": int(len(df)),
        "dataset_columns": int(df.shape[1]),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "missing_values_before_imputation": {
            k: int(v) for k, v in missing_summary.items() if v > 0
        },
        "metrics": metrics,
        "intercept": float(model.named_steps["regressor"].intercept_),
        "coefficients": coef_df.to_dict(orient="records"),
        "plot_path": str(plot_path),
    }

    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(results_payload, indent=2), encoding="utf-8")

    return results_payload


def main() -> None:
    """CLI entry point for the house price predictor."""
    parser = argparse.ArgumentParser(
        description="Train and evaluate a Linear Regression house price predictor."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help="Path to the input CSV file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to save evaluation metrics and diagnostic plots.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of data reserved for the test split (default: 0.2).",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for train/test splitting (default: 42).",
    )
    args = parser.parse_args()

    results = run_pipeline(
        csv_path=args.data,
        output_dir=args.output,
        test_size=args.test_size,
        random_state=args.random_state,
    )

    metrics = results["metrics"]
    print("=== House Price Predictor (Linear Regression) ===")
    print(f"Dataset: {results['dataset_rows']} rows, {results['dataset_columns']} columns")
    print(f"Split: {results['train_rows']} train / {results['test_rows']} test")
    print(f"Missing values imputed: {results['missing_values_before_imputation']}")
    print(f"Test RMSE: ${metrics['rmse']:,.2f}")
    print(f"Test MAE:  ${metrics['mae']:,.2f}")
    print(f"Test R^2:  {metrics['r2']:.4f}")
    print(f"Diagnostic plot saved to: {results['plot_path']}")


if __name__ == "__main__":
    main()
