"""Feature engineering for used-phone resale price models (no target leakage)."""

from __future__ import annotations

import numpy as np
import pandas as pd

# Visible / costly defects get higher weight than cosmetic or past-repair flags.
DAMAGE_WEIGHTS = {
    "screen_cracked": 3.0,
    "water_damage": 3.0,
    "body_damage": 2.0,
    "repair_history": 1.0,
}

_FLAG_COLUMNS = (
    "screen_cracked",
    "water_damage",
    "body_damage",
    "repair_history",
    "box_available",
    "charger_available",
    "has_5g",
)

_TRUTHY = {"1", "1.0", "true", "yes", "y", "t"}
_FALSY = {"0", "0.0", "false", "no", "n", "f", "", "nan", "none", "null"}


def _to_binary_flag(series: pd.Series) -> pd.Series:
    """Map boolean, Yes/No, and numeric flags to 0/1 floats without raising."""
    if pd.api.types.is_bool_dtype(series):
        return series.astype(float)

    numeric = pd.to_numeric(series, errors="coerce")
    if pd.api.types.is_numeric_dtype(series) and numeric.notna().all():
        return numeric.fillna(0).clip(lower=0, upper=1).astype(float)

    text = series.astype(str).str.strip().str.lower()
    mapped = pd.Series(np.nan, index=series.index, dtype=float)
    mapped = mapped.mask(text.isin(_TRUTHY), 1.0)
    mapped = mapped.mask(text.isin(_FALSY), 0.0)
    mapped = mapped.fillna(numeric.clip(lower=0, upper=1))
    return mapped.fillna(0.0).astype(float)


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` with derived usage/spec/damage features.

    Uses only predictors available at listing time. Never reads ``resale_price``.
    """
    out = df.copy()

    for col in _FLAG_COLUMNS:
        if col in out.columns:
            out[col] = _to_binary_flag(out[col])

    out["damage_score"] = sum(
        _to_binary_flag(out[col]) * weight
        if col in out.columns
        else 0.0
        for col, weight in DAMAGE_WEIGHTS.items()
    )

    box = out["box_available"] if "box_available" in out.columns else 0.0
    charger = out["charger_available"] if "charger_available" in out.columns else 0.0
    out["accessory_score"] = box + charger

    age = pd.to_numeric(out.get("age_months"), errors="coerce").fillna(0)
    hours = pd.to_numeric(out.get("usage_hours_per_day"), errors="coerce").fillna(0)
    out["total_usage_hours"] = age * 30 * hours

    processor = pd.to_numeric(out.get("processor_score"), errors="coerce")
    camera = pd.to_numeric(out.get("camera_score"), errors="coerce")
    out["specs_index"] = (processor + camera) / 2

    return out
