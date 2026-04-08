# ============================================================
# ESG INTELLIGENCE PLATFORM — Refactored app.py
# Modular, maintainable architecture with utility modules
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import yfinance as yf
import warnings
warnings.filterwarnings("ignore")

# Import utilities
from utils.constants import (
    COLOR_SCHEME, STRATEGY_PALETTE, RISK_LABELS, RISK_COLORS,
    MATPLOTLIB_THEME, DATA_PATHS, MODEL_PATHS
)
from utils.data_loader import load_all_data, load_all_models, get_ticker_esg, get_sector_tickers
from utils.formatters import (
    format_percentage, format_number, get_color_for_value,
    get_risk_badge, format_sentiment_badge, label_helper
)
from utils.model_handler import (
    predict_return, predict_risk_class, predict_greenwashing,
    detect_anomalies, prepare_features_for_inference
)
from components.metrics import (
    metric_card, display_metric_row, display_risk_badge,
    section_header, info_card
)

# ── PAGE CONFIG ──────────────────────────────────────────────
st.set_page_config(
    page_title="ESG Intelligence Platform",
    page_icon="▲",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── GLOBAL STYLESHEET ────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@300;400;500;600&family=IBM+Plex+Sans:wght@300;400;500;600&display=swap');

/* ── Root palette ── */
:root {
    --bg:        #0a0c0f;
    --bg2:       #111318;
    --bg3:       #181c22;
    --border:    #242830;
    --border2:   #2e3440;
    --text:      #e4e8f0;
    --text2:     #8892a4;
    --text3:     #556070;
    --accent:    #00d4a8;
    --accent2:   #0099cc;
    --warn:      #f5a623;
    --danger:    #e84855;
    --positive:  #00c48c;
    --negative:  #e84855;
    --neutral:   #8892a4;
    --font-mono: 'IBM Plex Mono', monospace;
    --font-sans: 'IBM Plex Sans', sans-serif;
}

/* ── Global reset ── */
html, body, [class*="css"] {
    font-family: var(--font-sans) !important;
    background-color: var(--bg) !important;
    color: var(--text) !important;
}

/* ── Hide Streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 1.5rem 2.5rem 2rem 2.5rem !important; max-width: 1400px !important; }
.stDeployButton { display: none !important; }

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 4px; height: 4px; }
::-webkit-scrollbar-track { background: var(--bg2); }
::-webkit-scrollbar-thumb { background: var(--border2); border-radius: 2px; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: var(--bg2) !important;
    border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] * { font-family: var(--font-sans) !important; }
[data-testid="stSidebar"] .stMarkdown h2 {
    font-family: var(--font-mono) !important;
    font-size: 0.7rem !important;
    letter-spacing: 0.15em !important;
    text-transform: uppercase !important;
    color: var(--text3) !important;
    border-bottom: 1px solid var(--border) !important;
    padding-bottom: 0.5rem !important;
    margin-bottom: 1rem !important;
}

/* ── Navigation radio ── */
[data-testid="stHorizontalBlock"] { gap: 0 !important; }
div[role="radiogroup"] {
    display: flex !important;
    gap: 0 !important;
    border-bottom: 1px solid var(--border) !important;
    margin-bottom: 1.5rem !important;
}
div[role="radiogroup"] label {
    font-family: var(--font-mono) !important;
    font-size: 0.72rem !important;
    font-weight: 500 !important;
    letter-spacing: 0.08em !important;
    text-transform: uppercase !important;
    color: var(--text3) !important;
    padding: 0.65rem 1.2rem !important;
    border-bottom: 2px solid transparent !important;
    cursor: pointer !important;
    transition: all 0.15s ease !important;
    background: transparent !important;
    white-space: nowrap !important;
    margin: 0 !important;
}
div[role="radiogroup"] label:hover { color: var(--text) !important; }
div[role="radiogroup"] label[data-checked="true"],
div[role="radiogroup"] label[aria-checked="true"] {
    color: var(--accent) !important;
    border-bottom: 2px solid var(--accent) !important;
}
div[role="radiogroup"] > div { display: none !important; }

/* ── Metric cards ── */
[data-testid="metric-container"] {
    background: var(--bg2) !important;
    border: 1px solid var(--border) !important;
    border-radius: 4px !important;
    padding: 1rem 1.25rem !important;
}
[data-testid="stMetricLabel"] > div {
    font-family: var(--font-mono) !important;
    font-size: 0.65rem !important;
    letter-spacing: 0.1em !important;
    text-transform: uppercase !important;
    color: var(--text3) !important;
}
[data-testid="stMetricValue"] {
    font-family: var(--font-mono) !important;
    font-size: 1.4rem !important;
    font-weight: 600 !important;
    color: var(--text) !important;
}
[data-testid="stMetricDelta"] {
    font-family: var(--font-mono) !important;
    font-size: 0.72rem !important;
}

/* ── Inputs ── */
.stTextInput > div > div > input,
.stSelectbox > div > div > div,
.stMultiSelect > div > div {
    background: var(--bg2) !important;
    border: 1px solid var(--border2) !important;
    border-radius: 3px !important;
    color: var(--text) !important;
    font-family: var(--font-mono) !important;
    font-size: 0.85rem !important;
}
.stTextInput > div > div > input:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 1px var(--accent) !important;
}

/* ── Buttons ── */
.stButton > button {
    background: var(--accent) !important;
    color: #000 !important;
    border: none !important;
    border-radius: 3px !important;
    font-family: var(--font-mono) !important;
    font-size: 0.72rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.1em !important;
    text-transform: uppercase !important;
    padding: 0.5rem 1.5rem !important;
    transition: opacity 0.15s !important;
}
.stButton > button:hover { opacity: 0.85 !important; }

/* ── Slider ── */
.stSlider [data-baseweb="slider"] div[role="slider"] {
    background: var(--accent) !important;
    border-color: var(--accent) !important;
}

/* ── Dataframe ── */
[data-testid="stDataFrame"] {
    border: 1px solid var(--border) !important;
    border-radius: 4px !important;
}
.stDataFrame table {
    font-family: var(--font-mono) !important;
    font-size: 0.75rem !important;
}

/* ── Expander ── */
[data-testid="stExpander"] {
    background: var(--bg2) !important;
    border: 1px solid var(--border) !important;
    border-radius: 4px !important;
}
[data-testid="stExpander"] summary {
    font-family: var(--font-mono) !important;
    font-size: 0.75rem !important;
    font-weight: 500 !important;
    color: var(--text2) !important;
}

/* ── Toggle ── */
.stToggle { font-family: var(--font-mono) !important; font-size: 0.8rem !important; }

/* ── Divider ── */
hr { border-color: var(--border) !important; margin: 1.25rem 0 !important; }

/* ── Alerts ── */
.stAlert { font-family: var(--font-mono) !important; font-size: 0.8rem !important; }

/* ── Pyplot background ── */
.stPyplot { background: transparent !important; }

/* ── Section headers ── */
.section-header {
    font-family: var(--font-mono);
    font-size: 0.65rem;
    font-weight: 600;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    color: var(--text3);
    border-bottom: 1px solid var(--border);
    padding-bottom: 0.4rem;
    margin-bottom: 1rem;
}

/* ── Stat cards ── */
.stat-card {
    background: var(--bg2);
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 1.1rem 1.25rem;
    font-family: var(--font-mono);
}
.stat-card .label {
    font-size: 0.62rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--text3);
    margin-bottom: 0.3rem;
}
.stat-card .value {
    font-size: 1.5rem;
    font-weight: 600;
    color: var(--text);
    line-height: 1;
}
.stat-card .sub {
    font-size: 0.68rem;
    color: var(--text3);
    margin-top: 0.25rem;
}

/* ── Badge ── */
.badge {
    display: inline-block;
    font-family: var(--font-mono);
    font-size: 0.65rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    padding: 0.2rem 0.55rem;
    border-radius: 2px;
}

/* ── Strategy card ── */
.strategy-card {
    background: var(--bg2);
    border: 1px solid var(--border);
    border-left-width: 3px;
    border-radius: 4px;
    padding: 1rem 1.2rem;
    font-family: var(--font-mono);
    font-size: 0.78rem;
    height: 100%;
}
.strategy-card .s-name {
    font-size: 0.68rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--text3);
    margin-bottom: 0.75rem;
    font-weight: 600;
}
.strategy-card .s-row {
    display: flex;
    justify-content: space-between;
    padding: 0.2rem 0;
    border-bottom: 1px solid var(--border);
    color: var(--text2);
}
.strategy-card .s-row:last-child { border-bottom: none; }
.strategy-card .s-val { color: var(--text); font-weight: 500; }
.strategy-card .s-val.pos { color: var(--positive); }
.strategy-card .s-val.neg { color: var(--negative); }

/* ── GW risk category card ── */
.gw-card {
    background: var(--bg2);
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 1rem;
    font-family: var(--font-mono);
    text-align: center;
}
.gw-card .count { font-size: 2rem; font-weight: 600; color: var(--text); line-height: 1; }
.gw-card .cat { font-size: 0.62rem; letter-spacing: 0.12em; text-transform: uppercase; color: var(--text3); margin-top: 0.4rem; }

/* ── Page title ── */
.page-title {
    font-family: var(--font-mono);
    font-size: 0.65rem;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    color: var(--text3);
    margin-bottom: 0.15rem;
}
.page-headline {
    font-family: var(--font-mono);
    font-size: 1.6rem;
    font-weight: 600;
    color: var(--text);
    line-height: 1.15;
    letter-spacing: -0.01em;
}

/* ── Platform header bar ── */
.platform-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0.75rem 0;
    border-bottom: 1px solid var(--border);
    margin-bottom: 1.5rem;
    font-family: var(--font-mono);
}
.platform-bar .pname {
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    color: var(--accent);
}
.platform-bar .pinfo {
    font-size: 0.65rem;
    color: var(--text3);
    letter-spacing: 0.05em;
}
</style>
""", unsafe_allow_html=True)

# ── MATPLOTLIB THEME ─────────────────────────────────────────
plt.rcParams.update(MATPLOTLIB_THEME)

# ── SESSION STATE ─────────────────────────────────────────────
if "beginner" not in st.session_state:
    st.session_state.beginner = False

# ── SIDEBAR ───────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## Settings")
    st.session_state.beginner = st.toggle(
        "Simplified Labels",
        value=st.session_state.beginner,
        help="Replace quantitative terminology with plain descriptions"
    )
    st.markdown("---")
    st.markdown("## Reference")

    with st.expander("ESG Score"):
        st.write("Environmental, Social & Governance risk score from Sustainalytics. Higher value = greater unmanaged risk exposure.")
    with st.expander("Sharpe Ratio"):
        st.write("Annualised excess return per unit of volatility. Sharpe > 1.0 indicates risk-adjusted outperformance.")
    with st.expander("VaR / CVaR"):
        st.write("Value at Risk (VaR): maximum expected loss at a given confidence level. CVaR (Expected Shortfall): mean loss conditional on breaching the VaR threshold — always a more conservative figure.")
    with st.expander("Greenwashing Index"):
        st.write("Combined score synthesising XGBoost controversy probability (Part B) with NLP sentiment divergence. High score = large gap between ESG claims and market perception.")
    with st.expander("Anomaly Detection"):
        st.write("IsolationForest on 7 financial features. Contamination = 5%. Flags company-months with abnormal return/volatility/ESG profiles.")
    with st.expander("Walk-Forward Validation"):
        st.write("Chronological train/test split preventing look-ahead bias. Model is trained on 2020–2024 and evaluated on 2024–2026 exclusively.")
    with st.expander("ESG Momentum"):
        st.write("1-year change in ESG Total Score (ESG_Delta). Negative delta = improving ESG posture (lower risk). Used as a predictive signal in Module 1.")
    with st.expander("NLP Sentiment"):
        st.write("Ticker-level sentiment score derived from ESG news. In production: FinBERT on 10-K disclosures and Reuters headlines. Currently: proxy simulation anchored to ESG score.")

# ── LOAD DATA & MODELS ────────────────────────────────────────
try:
    (panel, esg_scores, ticker_sum, gw_scores, backtest, bt_metrics,
     anomalies, ci_preds, var_summary, var_sims) = load_all_data()
    models = load_all_models()
except Exception as e:
    st.error(f"Failed to load data/models: {str(e)}")
    st.stop()

beginner = st.session_state.beginner

# ── PLATFORM HEADER ───────────────────────────────────────────
st.markdown("""
<div class="platform-bar">
    <span class="pname">▲ ESG Intelligence Platform</span>
    <span class="pinfo">S&P 500 · 2020–2026 · XGBoost + IsolationForest + Monte Carlo</span>
</div>
""", unsafe_allow_html=True)

# ── NAVIGATION ────────────────────────────────────────────────
TAB_NAMES = [
    label_helper("Live Lookup", "Company Lookup", beginner),
    label_helper("Portfolio", "Portfolio Builder", beginner),
    label_helper("Backtesting", "Strategy Backtest", beginner),
    label_helper("Greenwashing", "Greenwashing Radar", beginner),
    label_helper("Anomalies", "Anomaly Monitor", beginner),
    label_helper("Risk Engine", "VaR / CVaR Engine", beginner),
]

active_tab = st.radio(
    "nav", TAB_NAMES, horizontal=True, label_visibility="collapsed"
)

st.markdown("---")

# ════════════════════════════════════════════════════════════════
# TAB ROUTER — Route to appropriate tab content
# ════════════════════════════════════════════════════════════════

if active_tab == TAB_NAMES[0]:
    # Import and display Tab 1
    st.info("Tab 1: Live Lookup — Coming soon with refactored modular code")
    
elif active_tab == TAB_NAMES[1]:
    st.info("Tab 2: Portfolio Builder — Coming soon with enhanced UI")
    
elif active_tab == TAB_NAMES[2]:
    st.info("Tab 3: Backtesting Engine — Coming soon with new visualizations")
    
elif active_tab == TAB_NAMES[3]:
    st.info("Tab 4: Greenwashing Radar — Coming soon")
    
elif active_tab == TAB_NAMES[4]:
    st.info("Tab 5: Anomaly Monitor — Coming soon")
    
elif active_tab == TAB_NAMES[5]:
    st.info("Tab 6: Risk Engine — Coming soon")
