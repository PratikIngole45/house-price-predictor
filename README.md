# House Price Predictor (Linear Regression)

An end-to-end Python and `scikit-learn` machine learning project that predicts residential house prices from property and neighborhood features using Linear Regression, complete with leak-free preprocessing, RMSE evaluation, diagnostic visualizations, unit tests, and an analytical report.

## Features

- **CSV Data Ingestion & Validation:** Loads housing records from `data/housing_data.csv` with schema and non-empty checks.
- **Leak-Free Preprocessing Pipeline:** Uses `scikit-learn` `ColumnTransformer` and `Pipeline` to impute missing numeric values (median), impute missing categorical values (most frequent), and one-hot encode categorical features strictly on the training split.
- **Linear Regression Modeling:** Trains `sklearn.linear_model.LinearRegression` on an 80/20 train/test split (`random_state=42`).
- **Performance Evaluation & Diagnostics:** Computes **RMSE**, **MAE**, and **$R^2$** on the held-out test set, exports structured metrics to `outputs/metrics.json`, and generates an Actual vs. Predicted + Residuals diagnostic plot (`outputs/model_evaluation.png`).
- **Automated Testing:** Includes a `unittest` suite covering data loading, missing-value handling, pipeline training, and artifact generation.

## Project Structure

```text
Task16/
├── data/
│   └── housing_data.csv          # 500-row housing dataset with intentional missing values
├── outputs/
│   ├── metrics.json              # Saved evaluation metrics & learned coefficients
│   └── model_evaluation.png      # Actual vs. Predicted & Residuals plots
├── src/
│   └── house_price_predictor.py  # Main training, evaluation, and CLI script
├── tests/
│   └── test_predictor.py         # Unit tests for the prediction pipeline
├── REPORT.md                     # Concise evaluation & findings report
├── requirements.txt              # Python dependencies
└── README.md                     # Project documentation
```

## Installation

1. **Clone or open the project directory:**
   ```bash
   cd Task16
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## Usage

Run the full training and evaluation pipeline with default settings:

```bash
python src/house_price_predictor.py
```

Optional CLI flags:

```bash
python src/house_price_predictor.py --data data/housing_data.csv --output outputs --test-size 0.2 --random-state 42
```

### Example Output

```text
=== House Price Predictor (Linear Regression) ===
Dataset: 500 rows, 11 columns
Split: 400 train / 100 test
Missing values imputed: {'bedrooms': 14, 'bathrooms': 12, 'age_years': 24, 'garage_spaces': 14, 'lot_size_sqft': 27, 'neighborhood': 8}
Test RMSE: $23,417.00
Test MAE:  $19,488.34
Test R^2:  0.9661
Diagnostic plot saved to: ...\outputs\model_evaluation.png
```

## Results Summary

| Metric | Test Set Score |
| :--- | :--- |
| **RMSE** | `$23,417.00` |
| **MAE** | `$19,488.34` |
| **$R^2$** | `0.9661` |

For a detailed breakdown of preprocessing decisions, learned feature coefficients, and modeling limitations, see [REPORT.md](REPORT.md).

## Running Tests

Execute the unit test suite with:

```bash
python -m unittest discover -s tests -v
```
