# House Price Predictor — Evaluation Report

## 1. Objective
Build and evaluate a Linear Regression model (`scikit-learn`) to predict residential house prices from property and location features, following a reproducible preprocessing and train/test evaluation workflow.

## 2. Dataset & Preprocessing Summary
- **Source:** `data/housing_data.csv` (500 records, 10 input features, 1 target variable `price`).
- **Missing Values Handled:** 6 columns contained missing entries (`lot_size_sqft`: 27, `age_years`: 24, `bedrooms`: 14, `garage_spaces`: 14, `bathrooms`: 12, `neighborhood`: 8).
- **Imputation & Encoding:**
  - Numeric features were imputed using the **median** (`SimpleImputer(strategy="median")`).
  - Categorical features (`neighborhood`) were imputed using the **most frequent** category and encoded with `OneHotEncoder(handle_unknown="ignore")`.
  - All transformations were encapsulated inside a `scikit-learn` `Pipeline` (`ColumnTransformer` + `LinearRegression`) fit strictly on the training split to prevent data leakage.
- **Train/Test Split:** 80% training (400 rows) / 20% testing (100 rows) with `random_state=42`.

## 3. Model Performance (Test Set)

| Metric | Value | Interpretation |
| :--- | :--- | :--- |
| **RMSE** (Root Mean Squared Error) | **$23,417.00** | Typical prediction error magnitude on unseen houses |
| **MAE** (Mean Absolute Error) | **$19,488.34** | Average absolute dollar deviation from actual price |
| **$R^2$** (Coefficient of Determination) | **0.9661** | Model explains 96.61% of test-set price variance |

Diagnostic plots comparing actual vs. predicted prices and the residual error distribution are saved in `outputs/model_evaluation.png`.

## 4. Learned Feature Coefficients
Model intercept: **$66,415.22**

| Feature | Learned Coefficient ($) | Direction of Impact |
| :--- | ---: | :--- |
| `neighborhood_Rural` | -32,939.23 | Lower price relative to baseline |
| `neighborhood_Urban` | +29,724.96 | Higher price relative to baseline |
| `bathrooms` | +17,857.68 | Per additional bathroom |
| `garage_spaces` | +14,988.73 | Per additional garage space |
| `bedrooms` | +11,800.78 | Per additional bedroom |
| `stories` | +9,860.06 | Per additional story |
| `condition_score` | +7,054.38 | Per 1-point condition improvement |
| `distance_to_city_miles` | -3,267.13 | Per mile farther from city center |
| `neighborhood_Suburban` | +3,214.27 | Moderate positive neighborhood effect |
| `age_years` | -1,061.52 | Per year of property age |
| `area_sqft` | +149.00 | Per square foot of living area |
| `lot_size_sqft` | +2.76 | Per square foot of lot size |

## 5. Key Findings & Limitations
- **Strong Linear Fit:** With an $R^2$ of `0.9661` and RMSE of `$23,417.00`, linear regression captures the primary additive pricing structure across living area, location, amenities, and property age.
- **Primary Drivers:** Living area (`area_sqft`, ~$149/sq ft), neighborhood tier (`Urban` vs. `Rural`), bathrooms, and garage capacity exert the largest influence on predicted price.
- **Limitations & Next Steps:** Ordinary least squares assumes purely linear, additive relationships and homoscedastic errors. Exploring regularized models (Ridge/Lasso), interaction terms (e.g., `area_sqft * neighborhood`), or non-linear tree-based ensembles (Gradient Boosting / Random Forest) could further reduce RMSE on real-world housing datasets.
