from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from features import add_engineered_features  # noqa: E402

PIPELINE_PATH = ROOT / "models" / "resale_pipeline.joblib"
UI_OPTIONS_PATH = ROOT / "models" / "ui_options.json"

RAM_OPTS = [4, 6, 8, 12, 16]
STORAGE_OPTS = [64, 128, 256, 512, 1024]
CONDITION_ORDER = ["Excellent", "Good", "Fair", "Poor"]

BG = "#0B0B0D"
SURFACE = "#141417"
SURFACE_2 = "#1B1B20"
BORDER = "#25252B"
TEXT = "#F5F5F7"
MUTED = "#8E8E98"
MINT = "#C6EBC5"
ROSE = "#F4B8C4"
GRADIENT = "linear-gradient(135deg, #EFF2C0 0%, #E5D4F0 55%, #D8D8F6 100%)"

st.set_page_config(
    page_title="SpecWorth — Used Smartphone Trade-In Estimator",
    layout="wide",
    initial_sidebar_state="collapsed",
    menu_items={"Get help": None, "Report a bug": None, "About": None},
)

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');

html, body, [class*="stApp"] {{
  background-color: {BG} !important;
  color: {TEXT} !important;
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
}}
[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"],
#MainMenu, footer, header, [data-testid="stSidebar"] {{
  display: none !important;
  visibility: hidden !important;
}}
.block-container {{
  max-width: 1180px;
  padding: 1.2rem 1.8rem 3rem 1.8rem !important;
}}

/* Cards & Containers */
.sw-card {{
  background: {SURFACE};
  border: 1px solid {BORDER};
  border-radius: 20px;
  padding: 24px 26px;
  margin-bottom: 18px;
}}
.sw-hero {{
  background: {SURFACE};
  border: 1px solid {BORDER};
  border-radius: 22px;
  padding: 28px 30px;
  margin-bottom: 20px;
}}
.sw-eyebrow {{
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.72rem;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: {MUTED};
  margin-bottom: 6px;
}}
.sw-title {{
  font-family: 'Plus Jakarta Sans', sans-serif;
  font-size: 2.15rem;
  font-weight: 800;
  letter-spacing: -0.03em;
  color: {TEXT};
  margin: 0;
  line-height: 1.1;
}}
.sw-subtitle {{
  font-size: 1rem;
  color: {MUTED};
  margin: 6px 0 0 0;
}}
.sw-pill-row {{
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin-top: 14px;
}}
.sw-stat-pill {{
  background: {SURFACE_2};
  border: 1px solid {BORDER};
  border-radius: 999px;
  padding: 6px 13px;
  font-size: 0.78rem;
  color: {MUTED};
}}
.sw-stat-pill strong {{
  color: {TEXT};
  font-family: 'JetBrains Mono', monospace;
  font-weight: 600;
}}
.sw-about {{
  border-top: 1px solid {BORDER};
  margin-top: 18px;
  padding-top: 16px;
  color: #C7C7D1;
  font-size: 0.9rem;
  line-height: 1.6;
}}
.sw-sec-head {{
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  border-bottom: 1px solid {BORDER};
  padding-bottom: 12px;
  margin-bottom: 16px;
}}
.sw-sec-title {{
  font-family: 'Plus Jakarta Sans', sans-serif;
  font-size: 1.12rem;
  font-weight: 700;
  color: {TEXT};
  margin: 0;
}}
.sw-sec-meta {{
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.74rem;
  color: {MUTED};
}}

/* Pastel Hero Quote Card (Page 2) */
.sw-quote-card {{
  background: {GRADIENT};
  border-radius: 22px;
  padding: 24px;
  color: #111114;
  height: 100%;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
}}
.sw-quote-eyebrow {{
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.72rem;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  color: #3A3A44;
}}
.sw-quote-title {{
  font-family: 'Plus Jakarta Sans', sans-serif;
  font-size: 1.15rem;
  font-weight: 700;
  color: #111114;
  margin: 4px 0 18px 0;
}}
.sw-quote-inset {{
  background: #141417;
  border-radius: 16px;
  padding: 18px 20px;
  display: flex;
  justify-content: space-between;
  align-items: baseline;
}}
.sw-quote-inset-label {{
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.72rem;
  letter-spacing: 0.08em;
  color: {MUTED};
}}
.sw-quote-inset-val {{
  font-family: 'JetBrains Mono', monospace;
  font-size: 2rem;
  font-weight: 700;
  color: {TEXT};
  letter-spacing: -0.02em;
}}

/* Metric Cards (Page 2) */
.sw-kpi-card {{
  background: {SURFACE};
  border: 1px solid {BORDER};
  border-radius: 22px;
  padding: 22px 24px;
  height: 100%;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
}}
.sw-kpi-top {{
  display: flex;
  justify-content: space-between;
  align-items: baseline;
}}
.sw-kpi-big {{
  font-family: 'JetBrains Mono', monospace;
  font-size: 1.65rem;
  font-weight: 700;
  color: {TEXT};
}}
.sw-bar-track {{
  width: 100%;
  height: 9px;
  background: {SURFACE_2};
  border-radius: 999px;
  overflow: hidden;
  margin: 10px 0 14px 0;
}}
.sw-bar-fill {{
  height: 100%;
  background: {GRADIENT};
  border-radius: 999px;
}}
.sw-kpi-foot {{
  display: flex;
  justify-content: space-between;
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.78rem;
  color: {MUTED};
  border-top: 1px solid {BORDER};
  padding-top: 12px;
  margin-top: 8px;
}}

/* SHAP Breakdown Rows */
.shap-row {{
  background: {SURFACE_2};
  border: 1px solid {BORDER};
  border-radius: 14px;
  padding: 13px 16px;
  margin-bottom: 10px;
}}
.shap-head {{
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 8px;
  font-size: 0.88rem;
}}
.shap-name {{
  color: {TEXT};
  font-weight: 600;
}}
.shap-val {{
  font-family: 'JetBrains Mono', monospace;
  font-weight: 600;
  font-size: 0.86rem;
}}
.shap-track {{
  width: 100%;
  height: 7px;
  background: #101014;
  border-radius: 999px;
  overflow: hidden;
}}
.shap-fill-pos {{
  height: 100%;
  background: {MINT};
  border-radius: 999px;
}}
.shap-fill-neg {{
  height: 100%;
  background: {ROSE};
  border-radius: 999px;
}}

/* Style Streamlit Radio as Pill Buttons */
div[role="radiogroup"] {{
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
}}
div[role="radiogroup"] > label {{
  background: {SURFACE_2} !important;
  border: 1px solid {BORDER} !important;
  border-radius: 999px !important;
  padding: 6px 14px !important;
  margin: 0 !important;
  transition: all 0.15s ease;
}}
div[role="radiogroup"] > label > div:first-child {{
  display: none !important;
}}
div[role="radiogroup"] > label[data-checked="true"],
div[role="radiogroup"] > label:has(input:checked) {{
  background: {GRADIENT} !important;
  border-color: transparent !important;
}}
div[role="radiogroup"] > label[data-checked="true"] p,
div[role="radiogroup"] > label:has(input:checked) p {{
  color: #111114 !important;
  font-weight: 700 !important;
}}

/* Primary Pastel CTA Button */
button[kind="primary"] {{
  background: {GRADIENT} !important;
  color: #111114 !important;
  border: none !important;
  border-radius: 999px !important;
  font-weight: 700 !important;
  padding: 0.65rem 1.6rem !important;
}}
button[kind="primary"]:hover {{
  opacity: 0.92;
}}
button[kind="secondary"] {{
  background: {SURFACE_2} !important;
  color: {TEXT} !important;
  border: 1px solid {BORDER} !important;
  border-radius: 999px !important;
  font-weight: 600 !important;
}}

/* Widget Labels */
div[data-testid="stWidgetLabel"] p {{
  font-family: 'JetBrains Mono', monospace !important;
  font-size: 0.74rem !important;
  letter-spacing: 0.08em !important;
  text-transform: uppercase !important;
  color: {MUTED} !important;
}}
div[data-testid="stCheckbox"] label p {{
  font-family: 'Inter', sans-serif !important;
  font-size: 0.9rem !important;
  letter-spacing: 0 !important;
  text-transform: none !important;
  color: {TEXT} !important;
}}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def nearest(options: list[int], value: float) -> int:
    return int(min(options, key=lambda x: abs(x - value)))


@st.cache_data(show_spinner=False)
def load_ui_options(path_str: str) -> dict:
    with open(path_str, encoding="utf-8") as fh:
        return json.load(fh)


@st.cache_resource(show_spinner=False)
def load_pipeline(path_str: str):
    return joblib.load(path_str)


@st.cache_resource(show_spinner=False)
def load_explainer(_model):
    return shap.TreeExplainer(_model)


def inr(value: float) -> str:
    return f"₹{value:,.0f}"


def pretty_feature(name: str) -> str:
    raw = name.split("__", 1)[-1]
    return raw.replace("_", " ").replace("  ", " ").strip().title()


def build_listing(defaults: dict, overrides: dict) -> pd.DataFrame:
    row = dict(defaults)
    for key in ("damage_score", "accessory_score", "total_usage_hours", "specs_index"):
        row.pop(key, None)
    row.update(overrides)
    if str(row.get("brand", "")).lower() == "apple":
        row["os_type"] = "iOS"
    else:
        row["os_type"] = "Android"
    return pd.DataFrame([row])


def shap_top_effects(pipeline, listing: pd.DataFrame, n: int = 8) -> pd.DataFrame:
    preprocess = pipeline.named_steps["preprocess"]
    model = pipeline.named_steps["model"]
    transformed = preprocess.transform(listing)
    names = preprocess.get_feature_names_out()
    explainer = load_explainer(model)
    values = explainer.shap_values(transformed)
    if isinstance(values, list):
        values = values[0]
    values = np.asarray(values).reshape(-1)
    base_val = float(np.asarray(explainer.expected_value).reshape(-1)[0])
    out = pd.DataFrame({"feature": [pretty_feature(n_) for n_ in names], "effect": values})
    out = out.reindex(out["effect"].abs().sort_values(ascending=False).index).head(n)
    return out, base_val


def forecast_curve(pipeline, listing: pd.DataFrame, original_price: float, horizons: list[int]) -> pd.DataFrame:
    base = listing.iloc[0].to_dict()
    age0 = float(base["age_months"])
    batt0 = float(base["battery_health"])
    rows = []
    for months in horizons:
        nxt = dict(base)
        nxt["age_months"] = age0 + months
        batt_m = max(40.0, batt0 * (0.97 ** (months / 6.0)))
        nxt["battery_health"] = batt_m
        framed = add_engineered_features(pd.DataFrame([nxt]))
        pred = float(pipeline.predict(framed)[0])
        ret = (pred / original_price * 100.0) if original_price else 0.0
        rows.append(
            {
                "months": months,
                "label": "Now" if months == 0 else f"+{months} mo",
                "value": pred,
                "retention": ret,
                "battery": batt_m,
            }
        )
    return pd.DataFrame(rows)


def forecast_figure(curve: pd.DataFrame, mode: str) -> go.Figure:
    y_vals = curve["value"] if mode == "Projected Value (₹)" else curve["retention"]
    labels = [inr(v) for v in curve["value"]] if mode == "Projected Value (₹)" else [f"{v:.1f}%" for v in curve["retention"]]
    hover = "%{x}: ₹%{y:,.0f}<extra></extra>" if mode == "Projected Value (₹)" else "%{x}: %{y:.1f}%<extra></extra>"

    fig = go.Figure(
        go.Scatter(
            x=curve["label"],
            y=y_vals,
            mode="lines+markers+text",
            line=dict(color="#EFF2C0", width=3, shape="spline"),
            marker=dict(color="#141417", size=10, line=dict(color="#D8D8F6", width=2.5)),
            fill="tozeroy",
            fillcolor="rgba(216, 216, 246, 0.08)",
            text=labels,
            textposition="top center",
            textfont=dict(family="JetBrains Mono, monospace", color=TEXT, size=12),
            hovertemplate=hover,
        )
    )
    y_min = float(y_vals.min()) * 0.85
    y_max = float(y_vals.max()) * 1.12
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=TEXT, family="Inter, sans-serif", size=12),
        margin=dict(l=8, r=16, t=28, b=8),
        height=310,
        xaxis=dict(
            gridcolor="rgba(255,255,255,0.04)",
            linecolor=BORDER,
            tickfont=dict(family="JetBrains Mono, monospace", color=MUTED, size=11),
        ),
        yaxis=dict(
            range=[max(0, y_min), y_max],
            gridcolor="rgba(255,255,255,0.06)",
            linecolor=BORDER,
            tickfont=dict(family="JetBrains Mono, monospace", color=MUTED, size=11),
            zeroline=False,
            tickprefix="₹" if mode == "Projected Value (₹)" else "",
            ticksuffix="" if mode == "Projected Value (₹)" else "%",
            tickformat="," if mode == "Projected Value (₹)" else ".0f",
        ),
        showlegend=False,
    )
    return fig


# --- Load Artifacts ---
if not UI_OPTIONS_PATH.exists() or not PIPELINE_PATH.exists():
    st.error("Missing model artifacts. Run `python src/train.py` first.")
    st.stop()

ui = load_ui_options(str(UI_OPTIONS_PATH))
defaults = dict(ui.get("defaults", {}))
dropdowns = ui.get("dropdowns", {})
mae = float(ui.get("mae", ui.get("metrics", {}).get("mae", 1912.35)))
r2 = float(ui.get("metrics", {}).get("r2", 0.9776))
brands = dropdowns.get("brand", ["Apple", "Samsung", "Google", "OnePlus", "Xiaomi", "Vivo", "Realme"])
conditions = [c for c in CONDITION_ORDER if c in dropdowns.get("condition", CONDITION_ORDER)] or CONDITION_ORDER
pipeline = load_pipeline(str(PIPELINE_PATH))

# --- Session State Initialization ---
if "page" not in st.session_state:
    st.session_state.page = "configure"

state_defaults = {
    "brand": defaults.get("brand", brands[0]) if defaults.get("brand") in brands else brands[0],
    "original_price": float(defaults.get("original_price", 80000)),
    "ram_gb": nearest(RAM_OPTS, float(defaults.get("ram_gb", 8))),
    "storage_gb": nearest(STORAGE_OPTS, float(defaults.get("storage_gb", 256))),
    "has_5g": bool(int(float(defaults.get("has_5g", 1)))),
    "age_months": int(round(float(defaults.get("age_months", 18)))),
    "battery_health": int(round(float(defaults.get("battery_health", 86)))),
    "condition": defaults.get("condition", "Good") if defaults.get("condition") in conditions else "Good",
    "screen_cracked": bool(int(float(defaults.get("screen_cracked", 0)))),
    "water_damage": bool(int(float(defaults.get("water_damage", 0)))),
    "body_damage": bool(int(float(defaults.get("body_damage", 0)))),
    "repair_history": bool(int(float(defaults.get("repair_history", 0)))),
    "box_available": bool(int(float(defaults.get("box_available", 1)))),
    "charger_available": bool(int(float(defaults.get("charger_available", 1)))),
}
for k, v in state_defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# --- Top Navigation Bar ---
nav_l, nav_c1, nav_c2, nav_r = st.columns([0.26, 0.24, 0.24, 0.26], vertical_alignment="center")
with nav_l:
    st.markdown(
        '<div style="font-family:Plus Jakarta Sans,sans-serif;font-weight:800;font-size:1.15rem;letter-spacing:-0.02em;">SpecWorth</div>',
        unsafe_allow_html=True,
    )
with nav_c1:
    if st.button(
        "01. Configure Device",
        type="primary" if st.session_state.page == "configure" else "secondary",
        use_container_width=True,
    ):
        st.session_state.page = "configure"
        st.rerun()
with nav_c2:
    if st.button(
        "02. Valuation Report",
        type="primary" if st.session_state.page == "report" else "secondary",
        use_container_width=True,
    ):
        st.session_state.page = "report"
        st.rerun()
with nav_r:
    st.markdown(
        f'<div style="text-align:right;font-family:JetBrains Mono,monospace;font-size:0.76rem;color:{MUTED};">'
        f'LightGBM v1.0 &middot; R² {r2:.4f}</div>',
        unsafe_allow_html=True,
    )

st.markdown("<div style='height: 14px'></div>", unsafe_allow_html=True)

# =====================================================================
# PAGE 1: CONFIGURE DEVICE
# =====================================================================
if st.session_state.page == "configure":
    st.markdown(
        f"""
        <div class="sw-hero">
          <div class="sw-eyebrow">RESALE VALUATION ENGINE</div>
          <h1 class="sw-title">SpecWorth</h1>
          <p class="sw-subtitle">Used Smartphone Trade-In Estimator</p>
          <div class="sw-pill-row">
            <span class="sw-stat-pill">Model: <strong>LightGBM</strong></span>
            <span class="sw-stat-pill">Accuracy: <strong>R² {r2:.4f}</strong></span>
            <span class="sw-stat-pill">Avg Error: <strong>±{inr(mae)}</strong></span>
          </div>
          <div class="sw-about">
            <div class="sw-eyebrow" style="margin-bottom:4px;">ABOUT SPECWORTH</div>
            SpecWorth estimates fair trade-in and resale value using a tuned LightGBM regression model trained on 25,000 smartphone records. Every valuation is paired with SHAP feature-level transparency—showing exact rupee additions and deductions—alongside a 24-month depreciation forecast.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns(2, gap="medium")

    with col1:
        st.markdown(
            '<div class="sw-card"><div class="sw-sec-head">'
            '<div><div class="sw-eyebrow">SECTION 01</div><h3 class="sw-sec-title">Device Specifications</h3></div>'
            '<span class="sw-sec-meta">Hardware Profile</span></div>',
            unsafe_allow_html=True,
        )
        st.session_state.brand = st.radio(
            "Brand",
            brands,
            index=brands.index(st.session_state.brand),
            horizontal=True,
        )
        st.session_state.original_price = st.number_input(
            "Original Purchase Price (₹)",
            min_value=5000.0,
            max_value=300000.0,
            value=float(st.session_state.original_price),
            step=1000.0,
            format="%.0f",
        )
        p1, p2, p3, p4 = st.columns(4)
        for col_p, label, val in [(p1, "₹25k", 25000.0), (p2, "₹50k", 50000.0), (p3, "₹80k", 80000.0), (p4, "₹1.2L", 120000.0)]:
            with col_p:
                if st.button(label, key=f"preset_{label}", use_container_width=True):
                    st.session_state.original_price = val
                    st.rerun()

        st.session_state.ram_gb = st.radio(
            "RAM (GB)",
            RAM_OPTS,
            index=RAM_OPTS.index(st.session_state.ram_gb),
            format_func=lambda x: f"{x} GB",
            horizontal=True,
        )
        st.session_state.storage_gb = st.radio(
            "Storage",
            STORAGE_OPTS,
            index=STORAGE_OPTS.index(st.session_state.storage_gb),
            format_func=lambda x: "1 TB" if x == 1024 else f"{x} GB",
            horizontal=True,
        )
        st.session_state.has_5g = st.toggle("5G Connectivity", value=st.session_state.has_5g)
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        st.markdown(
            '<div class="sw-card"><div class="sw-sec-head">'
            '<div><div class="sw-eyebrow">SECTION 02</div><h3 class="sw-sec-title">Usage & Health</h3></div>'
            '<span class="sw-sec-meta">Wear Profile</span></div>',
            unsafe_allow_html=True,
        )
        st.session_state.age_months = st.slider(
            "Device Age (Months)",
            min_value=1,
            max_value=60,
            value=int(st.session_state.age_months),
        )
        st.session_state.battery_health = st.slider(
            "Battery Health (%)",
            min_value=50,
            max_value=100,
            value=int(st.session_state.battery_health),
        )
        st.session_state.condition = st.radio(
            "Overall Condition",
            conditions,
            index=conditions.index(st.session_state.condition),
            horizontal=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown(
        '<div class="sw-card"><div class="sw-sec-head">'
        '<div><div class="sw-eyebrow">SECTION 03</div><h3 class="sw-sec-title">Physical Condition & Accessories</h3></div>'
        '<span class="sw-sec-meta">Defects &amp; Box Items</span></div>',
        unsafe_allow_html=True,
    )
    c1, c2, c3 = st.columns(3)
    with c1:
        st.session_state.screen_cracked = st.checkbox("Screen Cracked", value=st.session_state.screen_cracked)
        st.session_state.repair_history = st.checkbox("Repair History", value=st.session_state.repair_history)
    with c2:
        st.session_state.water_damage = st.checkbox("Water Damage", value=st.session_state.water_damage)
        st.session_state.box_available = st.checkbox("Original Box Included", value=st.session_state.box_available)
    with c3:
        st.session_state.body_damage = st.checkbox("Body Damage", value=st.session_state.body_damage)
        st.session_state.charger_available = st.checkbox("Original Charger Included", value=st.session_state.charger_available)
    st.markdown("</div>", unsafe_allow_html=True)

    storage_txt = "1TB" if st.session_state.storage_gb == 1024 else f"{st.session_state.storage_gb}GB"
    summary_txt = (
        f"{st.session_state.brand} &bull; {st.session_state.ram_gb}GB / {storage_txt} &bull; "
        f"{'5G' if st.session_state.has_5g else '4G'} &bull; {st.session_state.age_months} mo &bull; "
        f"{st.session_state.battery_health}% Battery &bull; {st.session_state.condition}"
    )

    act_l, act_r = st.columns([0.68, 0.32], vertical_alignment="center")
    with act_l:
        st.markdown(
            f'<div class="sw-eyebrow">CONFIGURED SUMMARY</div>'
            f'<div style="font-weight:600;font-size:0.95rem;color:{TEXT};">{summary_txt}</div>',
            unsafe_allow_html=True,
        )
    with act_r:
        if st.button("Evaluate Trade-In Value →", type="primary", use_container_width=True):
            st.session_state.page = "report"
            st.rerun()

# =====================================================================
# PAGE 2: VALUATION REPORT
# =====================================================================
else:
    overrides = {
        "brand": st.session_state.brand,
        "original_price": float(st.session_state.original_price),
        "ram_gb": int(st.session_state.ram_gb),
        "storage_gb": int(st.session_state.storage_gb),
        "has_5g": int(st.session_state.has_5g),
        "age_months": int(st.session_state.age_months),
        "battery_health": int(st.session_state.battery_health),
        "condition": st.session_state.condition,
        "screen_cracked": int(st.session_state.screen_cracked),
        "water_damage": int(st.session_state.water_damage),
        "body_damage": int(st.session_state.body_damage),
        "repair_history": int(st.session_state.repair_history),
        "box_available": int(st.session_state.box_available),
        "charger_available": int(st.session_state.charger_available),
    }

    listing_raw = build_listing(defaults, overrides)
    listing = add_engineered_features(listing_raw)
    estimate = float(pipeline.predict(listing)[0])
    effects, base_val = shap_top_effects(pipeline, listing, n=8)
    curve = forecast_curve(pipeline, listing, overrides["original_price"], [0, 6, 12, 18, 24])

    low = max(0.0, estimate - mae)
    high = estimate + mae
    retained = (estimate / overrides["original_price"] * 100.0) if overrides["original_price"] else 0.0
    loss = max(0.0, overrides["original_price"] - estimate)

    storage_txt = "1TB" if overrides["storage_gb"] == 1024 else f"{overrides['storage_gb']}GB"
    summary_txt = (
        f"{overrides['brand']} &bull; {overrides['ram_gb']}GB / {storage_txt} &bull; "
        f"{'5G' if overrides['has_5g'] else '4G'} &bull; {overrides['age_months']} mo &bull; "
        f"{overrides['battery_health']}% Battery &bull; {overrides['condition']}"
    )

    top_l, top_r = st.columns([0.75, 0.25], vertical_alignment="center")
    with top_l:
        st.markdown(
            f'<div class="sw-eyebrow">ACTIVE DEVICE</div>'
            f'<div style="font-weight:600;font-size:0.95rem;color:{TEXT};">{summary_txt}</div>',
            unsafe_allow_html=True,
        )
    with top_r:
        if st.button("← Edit Device Specs", type="secondary", use_container_width=True):
            st.session_state.page = "configure"
            st.rerun()

    st.markdown("<div style='height: 12px'></div>", unsafe_allow_html=True)

    # --- Bento KPI Row ---
    k1, k2, k3 = st.columns([1.25, 1.0, 1.0], gap="medium")
    with k1:
        st.markdown(
            f"""
            <div class="sw-quote-card">
              <div>
                <div class="sw-quote-eyebrow">VALUATION QUOTE</div>
                <div class="sw-quote-title">Estimated Trade-In Value</div>
              </div>
              <div class="sw-quote-inset">
                <span class="sw-quote-inset-label">NET QUOTE</span>
                <span class="sw-quote-inset-val">{inr(estimate)}</span>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k2:
        bar_w = min(100.0, max(0.0, retained))
        st.markdown(
            f"""
            <div class="sw-kpi-card">
              <div>
                <div class="sw-kpi-top">
                  <span class="sw-eyebrow">VALUE RETAINED</span>
                  <span class="sw-kpi-big">{retained:.1f}%</span>
                </div>
                <div style="font-size:0.8rem;color:{MUTED};margin-top:2px;">of original purchase price</div>
                <div class="sw-bar-track"><div class="sw-bar-fill" style="width:{bar_w:.1f}%;"></div></div>
              </div>
              <div class="sw-kpi-foot">
                <span>Original: {inr(overrides['original_price'])}</span>
                <span style="color:{ROSE};">Loss: -{inr(loss)}</span>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f"""
            <div class="sw-kpi-card">
              <div>
                <div class="sw-kpi-top">
                  <span class="sw-eyebrow">FAIR MARKET RANGE</span>
                  <span class="sw-stat-pill" style="padding:2px 10px;">{overrides['condition']}</span>
                </div>
                <div class="sw-kpi-big" style="font-size:1.35rem;margin-top:10px;">{inr(low)} – {inr(high)}</div>
                <div style="font-size:0.78rem;color:{MUTED};margin-top:4px;font-family:JetBrains Mono,monospace;">± MAE {inr(mae)} confidence band</div>
              </div>
              <div class="sw-kpi-foot">
                <span>Model Confidence</span>
                <span style="color:{TEXT};font-weight:600;">High ({r2 * 100:.1f}%)</span>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 20px'></div>", unsafe_allow_html=True)

    # --- Section 1: Price Breakdown (SHAP) ---
    st.markdown(
        f'<div class="sw-card"><div class="sw-sec-head">'
        f'<div><div class="sw-eyebrow">EXPLAINABILITY &middot; SHAP</div>'
        f'<h3 class="sw-sec-title">Price Breakdown (SHAP Valuation Impact)</h3></div>'
        f'<span class="sw-sec-meta">Base Value: {inr(base_val)}</span></div>',
        unsafe_allow_html=True,
    )
    shap_filter = st.radio(
        "Filter Factors",
        ["All Factors", "Value Boosters", "Deductions"],
        horizontal=True,
        label_visibility="collapsed",
    )
    filtered = effects.copy()
    if shap_filter == "Value Boosters":
        filtered = filtered[filtered["effect"] >= 0]
    elif shap_filter == "Deductions":
        filtered = filtered[filtered["effect"] < 0]

    max_abs = float(effects["effect"].abs().max()) if len(effects) else 1.0
    if filtered.empty:
        st.caption("No factors match this filter for the current device configuration.")
    else:
        rows_html = []
        for _, row in filtered.iterrows():
            val = float(row["effect"])
            pct = max(4.0, (abs(val) / max_abs) * 100.0) if max_abs else 4.0
            sign = "+" if val >= 0 else "-"
            color = MINT if val >= 0 else ROSE
            fill_cls = "shap-fill-pos" if val >= 0 else "shap-fill-neg"
            rows_html.append(
                f"""
                <div class="shap-row">
                  <div class="shap-head">
                    <span class="shap-name">{row['feature']}</span>
                    <span class="shap-val" style="color:{color};">{sign}{inr(abs(val))}</span>
                  </div>
                  <div class="shap-track"><div class="{fill_cls}" style="width:{pct:.1f}%;"></div></div>
                </div>
                """
            )
        st.markdown("".join(rows_html), unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

    # --- Section 2: 24-Month Depreciation Forecast ---
    st.markdown(
        '<div class="sw-card"><div class="sw-sec-head">'
        '<div><div class="sw-eyebrow">TIME-SERIES PROJECTION</div>'
        '<h3 class="sw-sec-title">24-Month Depreciation Forecast</h3></div>'
        '<span class="sw-sec-meta">Age +6 mo &middot; Battery -3% / 6 mo</span></div>',
        unsafe_allow_html=True,
    )
    f_mode = st.radio(
        "Chart Metric",
        ["Projected Value (₹)", "Retention (%)"],
        horizontal=True,
        label_visibility="collapsed",
    )
    fc_left, fc_right = st.columns([0.68, 0.32], gap="medium")
    with fc_left:
        st.plotly_chart(
            forecast_figure(curve, f_mode),
            width="stretch",
            config={"displayModeBar": False, "responsive": True},
        )
    with fc_right:
        selected_label = st.radio(
            "Inspect Milestone",
            curve["label"].tolist(),
            horizontal=True,
        )
        m_row = curve[curve["label"] == selected_label].iloc[0]
        st.markdown(
            f"""
            <div style="background:{SURFACE_2};border:1px solid {BORDER};border-radius:16px;padding:18px;margin-top:8px;">
              <div class="sw-eyebrow">SELECTED MILESTONE &middot; {m_row['label']}</div>
              <div style="font-size:0.82rem;color:{MUTED};margin-top:8px;">Projected Trade-In Value</div>
              <div style="font-family:JetBrains Mono,monospace;font-size:1.75rem;font-weight:700;color:{TEXT};margin:4px 0 14px 0;">
                {inr(float(m_row['value']))}
              </div>
              <div style="display:grid;grid-template-columns:1fr 1fr;gap:10px;">
                <div style="background:{SURFACE};border:1px solid {BORDER};border-radius:12px;padding:10px 12px;">
                  <div style="font-size:0.72rem;color:{MUTED};">Retention</div>
                  <div style="font-family:JetBrains Mono,monospace;font-weight:700;font-size:1rem;color:{TEXT};">{float(m_row['retention']):.1f}%</div>
                </div>
                <div style="background:{SURFACE};border:1px solid {BORDER};border-radius:12px;padding:10px 12px;">
                  <div style="font-size:0.72rem;color:{MUTED};">Est. Battery</div>
                  <div style="font-family:JetBrains Mono,monospace;font-weight:700;font-size:1rem;color:{TEXT};">{float(m_row['battery']):.0f}%</div>
                </div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.markdown("</div>", unsafe_allow_html=True)