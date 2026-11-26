# SpecWorth - Used Smartphone Trade-In & Resale Value Estimator
**Live App:** [Launch SpecWorth on Streamlit Cloud](https://your-live-url.streamlit.app)

An end-to-end Machine Learning regression pipeline and interactive Streamlit web application that estimates fair trade-in values for used smartphones, explains every valuation via SHAP, and forecasts 24-month depreciation.

---

## 1. Dataset Description
* **Source:** Used Phone Price Prediction Dataset (Kaggle, 28 features, target: `resale_price`).
* **Sampling:** A reproducible random sample of **25,000 rows** (`random_state=42`) was extracted from the 1M-row dataset for fast 5-fold cross-validation and hyperparameter tuning without sacrificing generalization.
* **Challenges & Biases:**
  * The dataset is synthetically generated using depreciation rules and market noise; while clean, real-world regional pricing fluctuates more sharply when new flagship models launch.
  * The `model` column has high cardinality and is largely redundant once `brand`, `original_price`, and hardware specs are present, so it was dropped to prevent overfitting.

## 2. Exploratory Data Analysis (EDA)
Key insights from `notebooks/eda_and_modeling.ipynb`:
* **Depreciation & Retention:** `resale_price` scales strongly with `original_price`, with premium brands retaining a higher percentage of their original value over time.
* **Condition & Defects:** Moving from *Excellent* to *Poor* condition and introducing physical defects (`screen_cracked`, `water_damage`, `body_damage`) causes sharp, non-linear drops in resale value.
* **Usage Decay:** Higher `age_months` and lower `battery_health` consistently correlate with lower valuations.

## 3. Data Pre-processing & Feature Engineering
Implemented in `src/features.py` and `src/train.py` using `sklearn.pipeline.Pipeline` and `ColumnTransformer` to prevent data leakage:
* **Engineered Features:**
  * `damage_score`: Weighted sum of `screen_cracked`, `water_damage`, `body_damage`, and `repair_history`.
  * `accessory_score`: Combined score for `box_available` and `charger_available`.
  * `total_usage_hours`: `age_months * 30 * usage_hours_per_day`.
  * `specs_index`: Average of `processor_score` and `camera_score`.
* **Transformations:** Median/most-frequent imputation (`SimpleImputer`), `StandardScaler` for numerical features, `OrdinalEncoder` for `condition`, and `OneHotEncoder(handle_unknown='ignore')` for categoricals.

## 4. Model Execution & Hyperparameter Tuning
Four regression models were benchmarked using **5-fold Cross-Validation** on the 80% training split:

| Model | CV RMSE | CV MAE | CV R² |
| :--- | :---: | :---: | :---: |
| Ridge Regression | 6,868.34 ± 119.11 | 4,807.88 ± 71.25 | 0.8321 ± 0.0050 |
| Random Forest | 4,627.86 ± 103.43 | 3,326.86 ± 75.95 | 0.9238 ± 0.0026 |
| XGBoost | 2,609.27 ± 53.41 | 2,011.90 ± 33.29 | 0.9758 ± 0.0008 |
| **LightGBM** | **2,543.88 ± 36.70** | **1,968.12 ± 31.15** | **0.9770 ± 0.0007** |

* **Hyperparameter Tuning:** Tuned LightGBM via `RandomizedSearchCV` (`n_iter=10`, `cv=3`), selecting `n_estimators=200`, `max_depth=8`, `num_leaves=31`, `learning_rate=0.1`, `subsample=0.7`, and `colsample_bytree=0.85`.

## 5. Model Evaluation
Evaluated on the held-out **20% test set**:
* **RMSE:** `2,452.49`
* **MAE:** `1,912.35`
* **MAPE:** `14.49%`
* **R²:** `0.9776`

Cross-validation confirmed low variance across folds (±0.0007 R²) and ruled out overfitting, with held-out test performance matching CV estimates.

## 6. GUI Design & Development
Built in `app.py` with **Streamlit** using a minimalist dark-mode layout:
* **Left Panel:** Device specs (Brand, Original Price, RAM, Storage, 5G), usage/health sliders, and defect/accessory toggles.
* **Right Panel:** Real-time KPI cards (Estimated Trade-In Value, Value Retained %, Fair Market Range `± MAE`), a **Price Breakdown** tab, and a **24-Month Forecast** tab.

## 7. Model Deployment & Monitoring
* **Platform:** Deployed on **Streamlit Community Cloud** directly from GitHub, loading the lightweight serialized pipeline (`models/resale_pipeline.joblib`).
* **Challenges & Security:** Excluded the raw 1M-row CSV via `.gitignore` to keep the repository lightweight; pinned dependencies in `requirements.txt` for reproducible builds.
* **Monitoring Plan:** In production, log live trade-in quotes vs. actual resale prices to track prediction drift (MAE/MAPE) and schedule quarterly retraining as new smartphone generations launch.

## 8. Additional Components
* **SHAP Explainability (`shap.TreeExplainer`):** Displays both global feature importance (in the notebook) and per-device local explanations (in the Streamlit app) so users see exactly how much each spec or defect adds or deducts.
* **24-Month Depreciation Simulator:** Projects future trade-in value at +6, +12, +18, and +24 months by incrementing device age and decaying battery health.

---

## Quick Start
```bash
pip install -r requirements.txt
python src/train.py
streamlit run app.py
