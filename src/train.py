"""Train and compare resale-price regressors; persist the tuned pipeline."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import KFold, RandomizedSearchCV, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

SRC_DIR = Path(__file__).resolve().parent
ROOT = SRC_DIR.parent
sys.path.insert(0, str(SRC_DIR))

from features import add_engineered_features  # noqa: E402

DATA_PATH = ROOT / "data" / "used_phones.csv"
MODELS_DIR = ROOT / "models"
PIPELINE_PATH = MODELS_DIR / "resale_pipeline.joblib"
UI_OPTIONS_PATH = MODELS_DIR / "ui_options.json"

SAMPLE_SIZE = 25_000
RANDOM_STATE = 42
TARGET = "resale_price"
DROP_COLUMNS = ["model"]  # high-cardinality; redundant with brand + specs

CONDITION_ORDER = ["Poor", "Fair", "Good", "Excellent"]

ORDINAL_FEATURES = ["condition"]
CATEGORICAL_FEATURES = ["brand", "os_type", "city_tier", "seller_type"]
NUMERIC_FEATURES = [
    "release_year",
    "ram_gb",
    "storage_gb",
    "screen_size_inches",
    "battery_capacity",
    "processor_score",
    "camera_score",
    "has_5g",
    "original_price",
    "purchase_year",
    "age_months",
    "usage_hours_per_day",
    "battery_health",
    "screen_cracked",
    "body_damage",
    "repair_history",
    "water_damage",
    "warranty_remaining_months",
    "box_available",
    "charger_available",
    "market_demand_score",
    "damage_score",
    "accessory_score",
    "total_usage_hours",
    "specs_index",
]

CV_SCORING = {
    "rmse": "neg_root_mean_squared_error",
    "mae": "neg_mean_absolute_error",
    "r2": "r2",
}

LGBM_PARAM_DISTRIBUTIONS = {
    "model__n_estimators": [100, 150, 200, 250, 300],
    "model__learning_rate": [0.03, 0.05, 0.08, 0.1],
    "model__num_leaves": [15, 31, 47],
    "model__max_depth": [4, 6, 8],
    "model__min_child_samples": [10, 20, 40],
    "model__subsample": [0.7, 0.85, 1.0],
    "model__colsample_bytree": [0.7, 0.85, 1.0],
}

XGB_PARAM_DISTRIBUTIONS = {
    "model__n_estimators": [100, 150, 200, 250, 300],
    "model__learning_rate": [0.03, 0.05, 0.08, 0.1],
    "model__max_depth": [3, 4, 5, 6],
    "model__min_child_weight": [1, 3, 5],
    "model__subsample": [0.7, 0.85, 1.0],
    "model__colsample_bytree": [0.7, 0.85, 1.0],
    "model__reg_lambda": [1.0, 1.5, 2.0],
}


def load_sample(path: Path, n: int = SAMPLE_SIZE, random_state: int = RANDOM_STATE) -> pd.DataFrame:
    df = pd.read_csv(path)
    if len(df) < n:
        raise ValueError(f"Expected at least {n} rows, found {len(df)} in {path}")
    return df.sample(n=n, random_state=random_state).reset_index(drop=True)


def build_preprocessor() -> ColumnTransformer:
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    ordinal_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OrdinalEncoder(
                    categories=[CONDITION_ORDER],
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
            ),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, NUMERIC_FEATURES),
            ("ord", ordinal_pipe, ORDINAL_FEATURES),
            ("cat", categorical_pipe, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def make_pipeline(estimator) -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocess", build_preprocessor()),
            ("model", estimator),
        ]
    )


def candidate_models() -> dict:
    from lightgbm import LGBMRegressor
    from xgboost import XGBRegressor

    return {
        "ridge": Ridge(alpha=1.0),
        "random_forest": RandomForestRegressor(
            n_estimators=100,
            max_depth=12,
            min_samples_leaf=4,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "xgboost": XGBRegressor(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.85,
            colsample_bytree=0.85,
            objective="reg:squarederror",
            n_jobs=-1,
            random_state=RANDOM_STATE,
            verbosity=0,
        ),
        "lightgbm": LGBMRegressor(
            n_estimators=200,
            max_depth=8,
            learning_rate=0.1,
            num_leaves=31,
            subsample=0.85,
            colsample_bytree=0.85,
            n_jobs=-1,
            random_state=RANDOM_STATE,
            verbosity=-1,
        ),
    }


def summarize_cv(cv_results: dict) -> dict:
    rmse = -cv_results["test_rmse"]
    mae = -cv_results["test_mae"]
    r2 = cv_results["test_r2"]
    return {
        "rmse_mean": float(rmse.mean()),
        "rmse_std": float(rmse.std()),
        "mae_mean": float(mae.mean()),
        "mae_std": float(mae.std()),
        "r2_mean": float(r2.mean()),
        "r2_std": float(r2.std()),
    }


def choose_boosting_model(cv_table: pd.DataFrame) -> str:
    """Prefer LightGBM / XGBoost so the saved artifact stays well under 10 MB."""
    gb = cv_table.loc[cv_table.index.intersection(["lightgbm", "xgboost"])]
    if gb.empty:
        raise RuntimeError("No gradient boosting model in the comparison table.")
    return gb["rmse_mean"].idxmin()


def param_distributions_for(name: str) -> dict:
    if name == "lightgbm":
        return LGBM_PARAM_DISTRIBUTIONS
    if name == "xgboost":
        return XGB_PARAM_DISTRIBUTIONS
    raise ValueError(f"No search grid defined for {name}")


def evaluate_test(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    mape = float(mean_absolute_percentage_error(y_true, y_pred) * 100)
    r2 = float(r2_score(y_true, y_pred))
    return {"rmse": rmse, "mae": mae, "mape": mape, "r2": r2}


def build_ui_options(sample: pd.DataFrame, test_metrics: dict) -> dict:
    dropdown_cols = CATEGORICAL_FEATURES + ORDINAL_FEATURES
    dropdowns = {}
    defaults = {}

    for col in dropdown_cols:
        values = sorted(sample[col].dropna().astype(str).unique().tolist())
        if col == "condition":
            values = [c for c in CONDITION_ORDER if c in values] + [
                c for c in values if c not in CONDITION_ORDER
            ]
        dropdowns[col] = values
        defaults[col] = str(sample[col].mode().iloc[0])

    numeric_defaults = sample[NUMERIC_FEATURES].apply(pd.to_numeric, errors="coerce")
    for col in NUMERIC_FEATURES:
        if col in dropdown_cols:
            continue
        median = numeric_defaults[col].median()
        defaults[col] = None if pd.isna(median) else float(median)

    return {
        "dropdowns": dropdowns,
        "defaults": defaults,
        "mae": test_metrics["mae"],
        "metrics": test_metrics,
        "target": TARGET,
        "dropped_columns": DROP_COLUMNS,
    }


def main() -> None:
    print(f"Loading {SAMPLE_SIZE:,} rows from {DATA_PATH} (random_state={RANDOM_STATE})...")
    raw = load_sample(DATA_PATH)
    framed = add_engineered_features(raw.drop(columns=[c for c in DROP_COLUMNS if c in raw.columns]))

    if TARGET not in framed.columns:
        raise KeyError(f"Target column {TARGET!r} not found")

    y = framed[TARGET]
    X = framed.drop(columns=[TARGET])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    rows = {}
    print("\n5-fold CV comparison (RMSE / MAE / R²):")
    for name, estimator in candidate_models().items():
        pipe = make_pipeline(estimator)
        scores = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring=CV_SCORING,
            n_jobs=-1,
        )
        summary = summarize_cv(scores)
        rows[name] = summary
        print(
            f"  {name:15s}  RMSE={summary['rmse_mean']:.2f}±{summary['rmse_std']:.2f}  "
            f"MAE={summary['mae_mean']:.2f}±{summary['mae_std']:.2f}  "
            f"R²={summary['r2_mean']:.4f}±{summary['r2_std']:.4f}"
        )

    cv_table = pd.DataFrame(rows).T
    best_gb = choose_boosting_model(cv_table)
    print(f"\nTuning {best_gb} with RandomizedSearchCV (n_iter=10, cv=3)...")

    search = RandomizedSearchCV(
        estimator=make_pipeline(candidate_models()[best_gb]),
        param_distributions=param_distributions_for(best_gb),
        n_iter=10,
        cv=3,
        scoring="neg_root_mean_squared_error",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=1,
    )
    search.fit(X_train, y_train)
    print(f"Best params: {search.best_params_}")
    print(f"Best CV RMSE: {-search.best_score_:.2f}")

    best_pipeline: Pipeline = search.best_estimator_
    y_pred = best_pipeline.predict(X_test)
    test_metrics = evaluate_test(y_test.to_numpy(), np.asarray(y_pred))
    print("\nHeld-out test (20%):")
    print(f"  RMSE={test_metrics['rmse']:.2f}")
    print(f"  MAE={test_metrics['mae']:.2f}")
    print(f"  MAPE={test_metrics['mape']:.2f}%")
    print(f"  R²={test_metrics['r2']:.4f}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, PIPELINE_PATH)
    ui_options = build_ui_options(framed, test_metrics)
    ui_options["tuned_model"] = best_gb
    ui_options["best_params"] = {k: _jsonify(v) for k, v in search.best_params_.items()}
    UI_OPTIONS_PATH.write_text(json.dumps(ui_options, indent=2), encoding="utf-8")
    print(f"\nSaved pipeline -> {PIPELINE_PATH}")
    print(f"Saved UI options -> {UI_OPTIONS_PATH}")


def _jsonify(value):
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


if __name__ == "__main__":
    main()
