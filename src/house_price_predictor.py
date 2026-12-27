"""House Price Predictor using Linear Regression and scikit-learn."""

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

TARGET_COLUMN = "price"
DEFAULT_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "housing_data.csv"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"


def load_data(csv_path: str | Path, target_col: str = TARGET_COLUMN) -> pd.DataFrame:
    """Load housing dataset from CSV and validate required target column."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at: {path}")
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"Dataset at {path} is empty.")
    if target_col not in df.columns:
        raise ValueError(f"Dataset must contain a '{target_col}' target column.")
    return df


def split_features_target(
    df: pd.DataFrame, target_col: str = TARGET_COLUMN
) -> tuple[pd.DataFrame, pd.Series]:
    """Separate feature matrix X and target vector y."""
    clean_df = df.dropna(subset=[target_col]).copy()
    return clean_df.drop(columns=[target_col]), clean_df[target_col]


def build_pipeline(numeric_features: list[str], categorical_features: list[str]) -> Pipeline:
    """Create a preprocessing + LinearRegression scikit-learn Pipeline."""
    num_pipe = Pipeline([("imputer", SimpleImputer(strategy="median"))])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", drop="if_binary")),
    ])
    preprocessor = ColumnTransformer([
        ("num", num_pipe, numeric_features),
        ("cat", cat_pipe, categorical_features),
    ])
    return Pipeline([("preprocessor", preprocessor), ("regressor", LinearRegression())])


def evaluate_model(
    model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series
) -> tuple[dict[str, float], np.ndarray]:
    """Predict on test data and compute RMSE, MAE, and R^2."""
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
    """Extract learned LinearRegression coefficients sorted by magnitude."""
    preprocessor: ColumnTransformer = model.named_steps["preprocessor"]
    regressor: LinearRegression = model.named_steps["regressor"]
    feature_names = list(numeric_features)
    if categorical_features:
        encoder: OneHotEncoder = preprocessor.named_transformers_["cat"].named_steps["encoder"]
        feature_names.extend(encoder.get_feature_names_out(categorical_features))
    coef_df = pd.DataFrame({"feature": feature_names, "coefficient": regressor.coef_})
    return coef_df.reindex(coef_df["coefficient"].abs().sort_values(ascending=False).index).reset_index(drop=True)


def save_diagnostic_plots(y_test: pd.Series, y_pred: np.ndarray, output_dir: str | Path) -> Path:
    """Save Actual vs. Predicted and Residuals plots to output_dir."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_path = out_dir / "model_evaluation.png"
    residuals = y_test.to_numpy() - y_pred

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].scatter(y_test, y_pred, alpha=0.65, edgecolors="k", linewidths=0.4)
    bounds = [min(float(y_test.min()), float(y_pred.min())), max(float(y_test.max()), float(y_pred.max()))]
    axes[0].plot(bounds, bounds, "r--", lw=1.8, label="Ideal Fit")
    axes[0].set(title="Actual vs. Predicted House Prices", xlabel="Actual Price ($)", ylabel="Predicted Price ($)")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].hist(residuals, bins=25, edgecolor="black", alpha=0.75)
    axes[1].axvline(0, color="red", linestyle="--", lw=1.8, label="Zero Error")
    axes[1].set(title="Test Set Residuals Distribution", xlabel="Residual (Actual - Predicted) ($)", ylabel="Frequency")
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
    """Execute the full house price prediction workflow and save outputs."""
    df = load_data(csv_path, target_col=TARGET_COLUMN)
    missing_summary = {k: int(v) for k, v in df.isna().sum().items() if v > 0}
    X, y = split_features_target(df, target_col=TARGET_COLUMN)
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)
    model = build_pipeline(num_cols, cat_cols)
    model.fit(X_train, y_train)

    metrics, y_pred = evaluate_model(model, X_test, y_test)
    coef_df = extract_coefficients(model, num_cols, cat_cols)
    plot_path = save_diagnostic_plots(y_test, y_pred, output_dir)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {
        "dataset_rows": int(len(df)),
        "dataset_columns": int(df.shape[1]),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "missing_values_before_imputation": missing_summary,
        "metrics": metrics,
        "intercept": float(model.named_steps["regressor"].intercept_),
        "coefficients": coef_df.to_dict(orient="records"),
        "plot_path": str(plot_path),
    }
    (out_dir / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def main() -> None:
    """CLI entry point for the house price predictor."""
    parser = argparse.ArgumentParser(description="Train and evaluate a Linear Regression house price predictor.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH, help="Path to the input CSV file.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR, help="Directory for evaluation outputs.")
    parser.add_argument("--test-size", type=float, default=0.2, help="Test split fraction (default: 0.2).")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed (default: 42).")
    args = parser.parse_args()

    res = run_pipeline(args.data, args.output, args.test_size, args.random_state)
    m = res["metrics"]
    print(f"=== House Price Predictor (Linear Regression) ===")
    print(f"Dataset: {res['dataset_rows']} rows, {res['dataset_columns']} columns | Split: {res['train_rows']} train / {res['test_rows']} test")
    print(f"Missing values imputed: {res['missing_values_before_imputation']}")
    print(f"Test RMSE: ${m['rmse']:,.2f} | Test MAE: ${m['mae']:,.2f} | Test R^2: {m['r2']:.4f}")
    print(f"Diagnostic plot saved to: {res['plot_path']}")


if __name__ == "__main__":
    main()
