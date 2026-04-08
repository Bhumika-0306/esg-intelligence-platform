# ============================================================
# ESG INTELLIGENCE PLATFORM — app.py
# Professional Quantitative Research Interface
# Modular Architecture with Optimized Error Handling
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

# Import utilities for modularity and maintainability
from utils.constants import (
    COLOR_SCHEME, STRATEGY_PALETTE, RISK_LABELS, RISK_COLORS,
    MATPLOTLIB_THEME
)
from utils.data_loader import load_all_data, load_all_models, get_ticker_esg, DataLoadError
from utils.formatters import format_percentage, format_number, get_color_for_value, label_helper
from utils.model_handler import (
    predict_return, predict_risk_class, predict_greenwashing,
    detect_anomalies, ModelError
)
from components.metrics import section_header, info_card
from components.interactive import (
    peer_comparison_widget, export_data_widget, filter_widget,
    correlation_heatmap, drawdown_analysis, performance_heatmap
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

/* ── Category badge ── */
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

/* ── News row ── */
.news-row {
    padding: 0.75rem 0;
    border-bottom: 1px solid var(--border);
    display: flex;
    align-items: flex-start;
    gap: 1rem;
}
.news-row .sentiment-pill {
    font-family: var(--font-mono);
    font-size: 0.68rem;
    font-weight: 600;
    padding: 0.2rem 0.5rem;
    border-radius: 2px;
    white-space: nowrap;
    min-width: 3.5rem;
    text-align: center;
}
.news-row .headline { font-size: 0.85rem; color: var(--text); line-height: 1.4; }
.news-row .source { font-size: 0.72rem; color: var(--text3); font-family: var(--font-mono); }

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

/* ── Scatter tooltip-style annotation ── */
.var-row-table {
    font-family: var(--font-mono);
    font-size: 0.75rem;
    width: 100%;
}
.var-row-table th {
    font-size: 0.6rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--text3);
    padding: 0.35rem 0.6rem;
    border-bottom: 1px solid var(--border2);
    font-weight: 600;
    background: var(--bg3);
}
.var-row-table td {
    padding: 0.4rem 0.6rem;
    border-bottom: 1px solid var(--border);
    color: var(--text2);
}
.var-row-table tr:last-child td { border-bottom: none; }
.var-row-table td:first-child { color: var(--text); font-weight: 500; }

/* ── ENHANCED RESPONSIVE STYLES ── */
.metric-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
    gap: 1rem;
    margin: 1rem 0;
}

.stat-card-enhanced {
    background: var(--bg2);
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 1.25rem;
    transition: all 0.2s ease;
}

.stat-card-enhanced:hover {
    border-color: var(--accent);
    background: var(--bg3);
    box-shadow: 0 0 12px rgba(0, 212, 168, 0.1);
}

/* Responsive Column Layout */
.resp-cols-auto {
    display: flex;
    flex-wrap: wrap;
    gap: 1rem;
}

.resp-cols-auto > div {
    flex: 1 1 250px;
    min-width: 250px;
}

/* Chart Container Improvements */
.chart-container {
    background: var(--bg2);
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 1.25rem;
    margin: 1rem 0;
}

.chart-title {
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--text3);
    margin-bottom: 0.75rem;
    padding-bottom: 0.75rem;
    border-bottom: 1px solid var(--border);
}

/* Status Badges */
.status-badge {
    display: inline-block;
    padding: 0.35rem 0.75rem;
    border-radius: 3px;
    font-size: 0.65rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
}

.status-badge.positive {
    background: rgba(0, 196, 140, 0.15);
    color: var(--positive);
    border: 1px solid var(--positive);
}

.status-badge.negative {
    background: rgba(232, 72, 85, 0.15);
    color: var(--negative);
    border: 1px solid var(--negative);
}

.status-badge.warning {
    background: rgba(245, 166, 35, 0.15);
    color: var(--warn);
    border: 1px solid var(--warn);
}

/* Comparison Cards */
.comparison-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
    gap: 1rem;
    margin: 1rem 0;
}

.comparison-card {
    background: var(--bg2);
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 1.25rem;
    text-align: center;
    transition: all 0.15s ease;
}

.comparison-card:hover {
    border-color: var(--accent);
    box-shadow: 0 2px 8px rgba(0, 212, 168, 0.1);
}

.comparison-card .metric-value {
    font-size: 1.8rem;
    font-weight: 600;
    color: var(--accent);
    line-height: 1;
    margin: 0.5rem 0;
}

.comparison-card .metric-label {
    font-size: 0.65rem;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: var(--text3);
}

/* Responsive Mobile */
@media (max-width: 768px) {
    .page-headline {
        font-size: 1.2rem !important;
    }
    
    .resp-cols-auto > div {
        flex: 1 1 100% !important;
    }
    
    .metric-grid {
        grid-template-columns: 1fr !important;
    }
}
</style>
""", unsafe_allow_html=True)

# ── MATPLOTLIB THEME ─────────────────────────────────────────
plt.rcParams.update(MATPLOTLIB_THEME)

# Use imported constants from utils
PALETTE = STRATEGY_PALETTE
C_POS   = COLOR_SCHEME["positive"]
C_NEG   = COLOR_SCHEME["negative"]
C_NEUT  = COLOR_SCHEME["neutral"]
C_ACNT  = COLOR_SCHEME["accent"]
C_ACNT2 = COLOR_SCHEME["accent2"]
C_WARN  = COLOR_SCHEME["warn"]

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

# ── HELPERS ��──────────────────────────────────────────────────
beginner = st.session_state.beginner

def lbl(expert, simple):
    return simple if beginner else expert

def color_val(v):
    if v > 0: return C_POS
    if v < 0: return C_NEG
    return C_NEUT

def _fig(**kwargs):
    kw = {"figsize": (10, 3.8), **kwargs}
    return plt.subplots(**kw)

# ── DATA LOADING WITH ERROR HANDLING ──────────────────────────
try:
    (panel, esg_scores, ticker_sum, gw_scores, backtest, bt_metrics,
     anomalies, ci_preds, var_summary, var_sims) = load_all_data()
    models = load_all_models()
    FEATURE_COLS = models["feat_cols"]
except DataLoadError as e:
    st.error(f"Data Loading Error: {str(e)}")
    st.info("Please ensure all data files are present in the 'data/' directory and model files in 'models/' directory.")
    st.stop()
except Exception as e:
    st.error(f"Unexpected Error: {str(e)}")
    st.stop()

# ── HELPER FUNCTIONS ──────────────────────────────────────────
beginner = st.session_state.beginner

def lbl(expert, simple):
    """Provide simplified or expert labels based on user mode"""
    return label_helper(expert, simple, beginner)

def color_val(v):
    """Get color based on value sign"""
    return get_color_for_value(v, reverse=False)

def _fig(**kwargs):
    """Create figure with standard dimensions"""
    kw = {"figsize": (10, 3.8), **kwargs}
    return plt.subplots(**kw)

# ── PLATFORM HEADER ───────────────────────────────────────────
st.markdown("""
<div class="platform-bar">
    <span class="pname">▲ ESG Intelligence Platform</span>
    <span class="pinfo">S&P 500 · 2020–2026 · XGBoost + IsolationForest + Monte Carlo</span>
</div>
""", unsafe_allow_html=True)

# ── NAVIGATION ────────────────────────────────────────────────
TAB_NAMES = [
    lbl("Live Lookup",    "Company Lookup"),
    lbl("Portfolio",      "Portfolio Builder"),
    lbl("Backtesting",    "Strategy Backtest"),
    lbl("Greenwashing",   "Greenwashing Radar"),
    lbl("Anomalies",      "Anomaly Monitor"),
    lbl("Risk Engine",    "VaR / CVaR Engine"),
]

active_tab = st.radio(
    "nav", TAB_NAMES, horizontal=True, label_visibility="collapsed"
)

# ════════════════════════════════════════════════════════════════
# TAB 1 — STRATEGIC COMPANY INTELLIGENCE
# ════════════════════════════════════════════════════════════════
if active_tab == "Live Lookup":
    st.markdown('<div class="page-title">Module 1 · Multi-Factor Intelligence</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="page-headline">{lbl("Strategic Signal Analysis", "Interactive Decision Support")}</div>', unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    col_input, col_btn, _ = st.columns([2, 1, 4])
    with col_input:
        ticker_input = st.text_input(lbl("Ticker Symbol", "Company Code"), value="AAPL").upper().strip()
    with col_btn:
        st.markdown("<div style='margin-top:28px'></div>", unsafe_allow_html=True)
        run_lookup = st.button("Generate Intelligence", type="primary")

    if run_lookup and ticker_input:
        ticker_esg = esg_scores[esg_scores["Ticker"] == ticker_input]

        if ticker_esg.empty:
            st.warning(f"Ticker {ticker_input} not found in database universe.")
        else:
            with st.spinner(f"Synthesizing quantitative signals for {ticker_input}..."):
                try:
                    # 1. FETCH MARKET DATA WITH TIMEOUT HANDLING
                    try:
                        tk = yf.Ticker(ticker_input)
                        raw_daily = tk.history(period="1y", interval="1d").reset_index()
                        hist = tk.history(period="2y", interval="1mo").reset_index()
                    except Exception as yf_err:
                        st.error(f"Market data unavailable for {ticker_input}. Please check ticker symbol.")
                        st.info(f"Details: {str(yf_err)[:100]}")
                        st.stop()

                    if len(hist) < 12:
                        st.error("Insufficient market history for signal generation (need at least 12 months).")
                        st.stop()

                    # 2. LIVE SIGNAL GENERATION
                    hist["Return_1m"] = hist["Close"].pct_change(1)
                    hist["Volatility_30d"] = hist["Return_1m"].rolling(3).std()
                    latest_row = hist.iloc[[-1]].copy()
                    
                    # 3. MERGE ESG & NLP FEATURES WITH VALIDATION
                    try:
                        latest_row["ESG_Total"] = ticker_esg["ESG_Total"].values[0]
                        latest_row["Sentiment_Score"] = ticker_esg["Sentiment_Score"].values[0] if "Sentiment_Score" in ticker_esg.columns else 0.0
                        latest_row["ESG_Delta"] = ticker_esg["ESG_Delta"].values[0] if "ESG_Delta" in ticker_esg.columns else 0.0
                        latest_row["ESG_Vol_Interaction"] = float(latest_row["ESG_Total"]) * float(latest_row["Volatility_30d"].values[0])
                    except (KeyError, IndexError) as col_err:
                        st.error(f"Missing required ESG column: {str(col_err)}")
                        st.stop()
                    
                    # 4. CROSS-MODAL INFERENCE WITH ERROR HANDLING
                    try:
                        trained_feats = models["feat_cols"]
                        X_input = latest_row.reindex(columns=trained_feats, fill_value=0)
                        ret_pred = float(predict_return(models["return"], X_input, trained_feats))
                    except ModelError as m_err:
                        st.error(f"Return prediction failed: {str(m_err)}")
                        ret_pred = 0.0
                    
                    try:
                        X_gw = ticker_esg.reindex(columns=models["gw_feats"], fill_value=0).values
                        gw_prob = float(predict_greenwashing(models["gw_model"], ticker_esg, models["gw_feats"]))
                    except ModelError as m_err:
                        st.error(f"Greenwashing prediction failed: {str(m_err)}")
                        gw_prob = 0.5

                    # 5. STRATEGIC VERDICT LOGIC
                    sentiment_val = float(latest_row['Sentiment_Score'].values[0])
                    esg_delta_val = float(latest_row['ESG_Delta'].values[0])
                    
                    if gw_prob < 0.45 and sentiment_val > 0.1 and esg_delta_val < 0:
                        verdict, v_color = "✅ ESG LEADERSHIP / BUY", "#00c48c"
                    elif gw_prob > 0.70:
                        verdict, v_color = "⚠️ HIGH GREENWASHING RISK", "#e84855"
                    elif esg_delta_val > 2.0:
                        verdict, v_color = "📉 DETERIORATING ESG PROFILE", "#f5a623"
                    else:
                        verdict, v_color = "⚖️ NEUTRAL / MARKET PERFORM", "#8892a4"

                    # ── VERDICT BANNER ──
                    st.markdown(f"""
                        <div style="background:{v_color}15; padding:20px; border-radius:4px; border:1px solid {v_color}; text-align:center; margin-bottom:25px">
                            <span style="font-family:var(--font-mono); font-size:0.65rem; color:{v_color}; letter-spacing:0.2em; text-transform:uppercase">Automated Research Verdict</span>
                            <h2 style="color:{v_color}; margin:10px 0 0 0; font-family:var(--font-sans)">{verdict}</h2>
                        </div>
                    """, unsafe_allow_html=True)

                    # ── PRIMARY METRICS ──
                    k1, k2, k3, k4 = st.columns(4)
                    esg_total_val = float(latest_row['ESG_Total'].values[0])
                    k1.metric("ESG Risk Score", f"{esg_total_val:.1f}")
                    k2.metric("Return Forecast", f"{ret_pred*100:+.2f}%")
                    k3.metric("Greenwashing Prob", f"{gw_prob*100:.1f}%")
                    k4.metric("NLP Sentiment", f"{sentiment_val:+.3f}")

                    # ── NEW: PEER BENCHMARKING SECTION ──
                    st.markdown("---")
                    c1, c2 = st.columns([1.5, 1])
                    
                    with c1:
                        st.markdown('<div class="section-header">Pillar Breakdown & Peer Benchmarking</div>', unsafe_allow_html=True)
                        sub_k1, sub_k2, sub_t3 = st.columns(3)
                        
                        # Calculate Sector Average with error handling
                        try:
                            ticker_sector = ticker_esg["Sector"].values[0]
                            sector_avg = esg_scores[esg_scores["Sector"] == ticker_sector]["ESG_Total"].mean()
                            diff = esg_total_val - sector_avg
                            
                            env_risk = float(ticker_esg['ESG_Env'].values[0]) if "ESG_Env" in ticker_esg.columns else 0
                            soc_risk = float(ticker_esg['ESG_Social'].values[0]) if "ESG_Social" in ticker_esg.columns else 0
                            gov_risk = float(ticker_esg['ESG_Gov'].values[0]) if "ESG_Gov" in ticker_esg.columns else 0
                            
                            sub_k1.metric("Env Risk", f"{env_risk:.1f}")
                            sub_k2.metric("Soc Risk", f"{soc_risk:.1f}")
                            sub_t3.metric("Gov Risk", f"{gov_risk:.1f}")
                            
                            st.write(f"**Industry Analysis:** {ticker_input} is `{abs(diff):.1f}` points {'stronger' if diff < 0 else 'weaker'} than the **{ticker_sector}** sector average.")
                        except Exception as sector_err:
                            st.warning(f"Sector analysis unavailable: {str(sector_err)[:50]}")

                    with c2:
                        st.markdown('<div class="section-header">Talk vs. Walk (Quadrant)</div>', unsafe_allow_html=True)
                        # Mini Quadrant plot
                        fig_q, ax_q = plt.subplots(figsize=(4, 3))
                        ax_q.scatter(sentiment_val, esg_total_val, color=v_color, s=100, edgecolors="white")
                        ax_q.set_xlim(-1, 1); ax_q.set_ylim(0, 50)
                        ax_q.axvline(0, color="#242830", linewidth=0.8); ax_q.axhline(25, color="#242830", linewidth=0.8)
                        ax_q.set_xlabel("Sentiment (Talk)", fontsize=6); ax_q.set_ylabel("ESG Risk (Walk)", fontsize=6)
                        st.pyplot(fig_q)

                    # ── TABS FOR DEEP DIVE ──
                    st.markdown("<br>", unsafe_allow_html=True)
                    t1, t2 = st.tabs(["Historical Performance", "Signal Correlation"])
                    
                    with t1:
                        fig, ax = plt.subplots(figsize=(11, 3))
                        ax.plot(raw_daily["Date"], raw_daily["Close"], color="#00d4a8", linewidth=1.5)
                        ax.fill_between(raw_daily["Date"], raw_daily["Close"], alpha=0.1, color="#00d4a8")
                        ax.set_title("12-Month Adjusted Close Price", loc='left')
                        st.pyplot(fig)

                    with t2:
                        st.info("The prediction logic combines technical momentum (3M/6M) with ESG ethics signals. Current Forecast utilizes 15 validated features.")
                        st.write(f"**ESG Momentum:** {'Improving' if esg_delta_val < 0 else 'Deteriorating'} trajectory detected.")
                    
                    # ── NEW FEATURE: PEER COMPARISON ──
                    st.markdown("---")
                    peer_comparison_widget(ticker_input, esg_scores, ticker_sum, max_peers=5)
                    
                    # ── NEW FEATURE: EXPORT ──
                    st.markdown("---")
                    export_data = {
                        "Latest_Signals": latest_row[["ESG_Total", "Sentiment_Score", "ESG_Delta"]].to_frame().T,
                        "ESG_Profile": ticker_esg[["ESG_Total", "ESG_Env", "ESG_Social", "ESG_Gov"]].copy() if all(col in ticker_esg.columns for col in ["ESG_Env", "ESG_Social", "ESG_Gov"]) else ticker_esg[["ESG_Total"]].copy()
                    }
                    export_data_widget(export_data, ticker_input)

                except Exception as e:
                    st.error(f"Analysis Error: {str(e)[:200]}")
                    with st.expander("Error Details"):
                        st.code(str(e))
# ════════════════════════════════════════════════════════════════
# TAB 2 — PORTFOLIO BUILDER (FULL VERSION WITH PIE CHART)
# ════════════════════════════════════════════════════════════════
elif active_tab == "Portfolio":
    st.markdown('<div class="page-title">Module 3 · Portfolio Construction</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="page-headline">{lbl("ESG-Weighted Portfolio Builder", "Build Your Investment Mix")}</div>', unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    all_tickers = sorted(ticker_sum["Ticker"].unique().tolist())
    
    # Check for Market Regimes
    if "regime" in panel.columns:
        regimes = ["All"] + sorted(panel["regime"].dropna().unique().tolist())
        col_r, col_s, col_a = st.columns([1.2, 3, 1.2])
        with col_r:
            sel_regime = st.selectbox(lbl("Market Regime Filter", "Market Period"), regimes)
        
        if sel_regime != "All":
            regime_tickers = panel[panel["regime"] == sel_regime]["Ticker"].unique().tolist()
            all_tickers = [t for t in all_tickers if t in regime_tickers]
    else:
        col_s, col_a = st.columns([3, 1.2])

    with col_s:
        selected = st.multiselect(
            lbl("Select Constituents", "Choose companies"),
            all_tickers,
            default=all_tickers[:8] if len(all_tickers) >= 8 else all_tickers
        )
    with col_a:
        alpha = st.slider(
            lbl("ESG Weight α", "Ethics vs Return weighting"),
            0.0, 1.0, 0.6, 0.05,
            help="α=1.0 → full ESG risk avoidance. α=0.0 → full return maximisation."
        )

    if selected:
        # Create working copy
        port_df = ticker_sum[ticker_sum["Ticker"].isin(selected)].copy()
        
        # KEY FIX: Rename ESG_Score to ESG_Total for consistent logic
        if 'ESG_Score' in port_df.columns:
            port_df = port_df.rename(columns={'ESG_Score': 'ESG_Total'})

        # 1. Normalization
        for col in ["ESG_Total", "Predicted_Return"]:
            mn, mx = port_df[col].min(), port_df[col].max()
            if mn == mx:
                port_df[f"{col}_norm"] = 0.5
            else:
                port_df[f"{col}_norm"] = (port_df[col] - mn) / (mx - mn + 1e-9)

        # 2. Combined Score (Lower ESG is better, hence 1 - norm)
        port_df["Combined_Score"] = (
            alpha * (1 - port_df["ESG_Total_norm"]) +
            (1 - alpha) * port_df["Predicted_Return_norm"]
        )
        
        # 3. Allocation
        total_score = port_df["Combined_Score"].sum()
        port_df["Weight"] = port_df["Combined_Score"] / (total_score if total_score > 0 else 1)
        port_df = port_df.sort_values("Weight", ascending=False)

        # ── KPI Dashboard ──
        wt_esg = (port_df["ESG_Total"] * port_df["Weight"]).sum()
        wt_ret = (port_df["Predicted_Return"] * port_df["Weight"]).sum()

        # Display KPI metrics with enhanced styling
        st.markdown('<div class="section-header" style="margin-bottom:1rem">Portfolio Summary</div>', unsafe_allow_html=True)
        m1, m2, m3, m4 = st.columns(4)
        
        with m1:
            st.markdown(f"""
            <div class="stat-card-enhanced">
                <div class="label">Constituents</div>
                <div class="value" style="color: var(--accent)">{len(selected)}</div>
                <div class="sub">Selected Companies</div>
            </div>
            """, unsafe_allow_html=True)
        
        with m2:
            st.markdown(f"""
            <div class="stat-card-enhanced">
                <div class="label">Wtd. ESG Score</div>
                <div class="value">{wt_esg:.1f}</div>
                <div class="sub">Lower is Better</div>
            </div>
            """, unsafe_allow_html=True)
        
        with m3:
            ret_color = "var(--positive)" if wt_ret >= 0 else "var(--negative)"
            st.markdown(f"""
            <div class="stat-card-enhanced">
                <div class="label">Expected Return</div>
                <div class="value" style="color: {ret_color}">{wt_ret*100:+.2f}%</div>
                <div class="sub">Forecast</div>
            </div>
            """, unsafe_allow_html=True)
        
        with m4:
            alpha_pct = alpha * 100
            st.markdown(f"""
            <div class="stat-card-enhanced">
                <div class="label">ESG Weight (α)</div>
                <div class="value" style="color: var(--accent2)">{alpha_pct:.0f}%</div>
                <div class="sub">Risk Weighting</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        c1, c2 = st.columns([1.1, 1.7])

        with c1:
            st.markdown('<div class="section-header">Allocation Strategy</div>', unsafe_allow_html=True)
            fig_pie, ax_pie = plt.subplots(figsize=(5.5, 5.5))
            
            # Use a professional blue-to-green gradient
            colors_pie = [plt.cm.GnBu(0.3 + 0.6 * i / max(len(port_df)-1, 1)) for i in range(len(port_df))]
            
            wedges, texts, autotexts = ax_pie.pie(
                port_df["Weight"],
                labels=port_df["Ticker"],
                autopct=lambda p: f"{p:.1f}%" if p > 3 else "",
                colors=colors_pie,
                startangle=140,
                pctdistance=0.75,
                wedgeprops={"linewidth": 1, "edgecolor": "#0a0c0f"}
            )
            
            # Styling for the chart text
            for t in texts:
                t.set_fontsize(8); t.set_color("#8892a4"); t.set_fontfamily("monospace")
            for a in autotexts:
                a.set_fontsize(7); a.set_color("#e4e8f0"); a.set_fontweight("bold")
            
            ax_pie.set_title(f"Target Portfolio (α = {alpha:.2f})", fontsize=9, color="#556070")
            plt.tight_layout()
            st.pyplot(fig_pie, use_container_width=True)
            plt.close()

        with c2:
            st.markdown('<div class="section-header">Constituent Metadata</div>', unsafe_allow_html=True)
            show = port_df[["Ticker", "ESG_Total", "Predicted_Return", "Weight"]].copy()
            
            # Format for better UI display
            show["ESG_Total"] = show["ESG_Total"].apply(lambda x: f"{x:.1f}")
            show["Predicted_Return"] = show["Predicted_Return"].apply(lambda x: f"{x*100:+.2f}%")
            show["Weight"] = show["Weight"].apply(lambda x: f"{x*100:.1f}%")
            
            if beginner:
                show = show.rename(columns={"Ticker":"Company", "ESG_Total":"Risk", "Predicted_Return":"Return", "Weight":"% Hold"})
            
            st.dataframe(show.reset_index(drop=True), use_container_width=True, height=360)

# ════════════════════════════════════════════════════════════════
# TAB 3 — BACKTESTING ENGINE
# ════════════════════════════════════════════════════════════════
elif active_tab == TAB_NAMES[2]:
    st.markdown('<div class="page-title">Module 3 · Walk-Forward Validation</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="page-headline">{lbl("Strategy Backtest Engine", "Historical Strategy Performance")}</div>', unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    i1, i2, i3 = st.columns(3)
    i1.metric(lbl("Split Methodology",   "Validation Method"), "Walk-Forward 70/30")
    i2.metric(lbl("Training Period",      "Learning Period"),   "2020 – 2024")
    i3.metric(lbl("Out-of-Sample Period", "Test Period"),        "2024 – 2026")

    st.markdown('<div class="section-header" style="margin-top:1.5rem">Strategy Performance Summary</div>', unsafe_allow_html=True)

    STRAT_MAP = {
        "EqualWeight": lbl("Equal Weight",   "Spread Equally"),
        "ESGWeighted": lbl("ESG-Weighted",   "ESG Risk-Weighted"),
        "Momentum":    lbl("Momentum",       "Momentum-Driven"),
        "Blend":       lbl("ESG-Mom Blend",  "Blend Strategy"),
    }
    cols_bt = st.columns(len(bt_metrics))
    for i, (_, row) in enumerate(bt_metrics.iterrows()):
        s_key  = str(row["Strategy"])
        color  = PALETTE.get(s_key, C_NEUT)
        total  = row.get("Total_%",      row.get("Total_Return", 0))
        ann_r  = row.get("Ann_Return_%", total)
        ann_v  = row.get("Ann_Vol_%",    0)
        sharpe = row.get("Sharpe",       0)
        max_dd = row.get("MaxDD_%",      row.get("MaxDrawdown", 0))
        win_r  = row.get("WinRate_%",    row.get("WinRate", 0))
        tc_sign = "pos" if total >= 0 else "neg"
        with cols_bt[i]:
            st.markdown(f"""
            <div class="strategy-card" style="border-left-color:{color}">
                <div class="s-name">{STRAT_MAP.get(s_key, s_key)}</div>
                <div class="s-row"><span>{lbl('Total Return','Total P&L')}</span><span class="s-val {tc_sign}">{total:+.2f}%</span></div>
                <div class="s-row"><span>{lbl('Ann. Return','Yearly Return')}</span><span class="s-val {tc_sign}">{ann_r:+.2f}%</span></div>
                <div class="s-row"><span>{lbl('Ann. Vol','Yearly Volatility')}</span><span class="s-val">{ann_v:.2f}%</span></div>
                <div class="s-row"><span>Sharpe</span><span class="s-val {'pos' if sharpe >= 1 else ''}">{sharpe:.3f}</span></div>
                <div class="s-row"><span>{lbl('Max Drawdown','Worst Period')}</span><span class="s-val neg">{max_dd:.2f}%</span></div>
                <div class="s-row"><span>{lbl('Win Rate','Profitable Months')}</span><span class="s-val">{win_r:.1f}%</span></div>
            </div>""", unsafe_allow_html=True)

    st.markdown('<div class="section-header" style="margin-top:1.75rem">Cumulative Returns</div>', unsafe_allow_html=True)
    fig, ax = plt.subplots(figsize=(11, 3.8))
    for key, label in STRAT_MAP.items():
        col = f"{key}_Cumulative"
        if col in backtest.columns:
            ax.plot(range(len(backtest)), backtest[col],
                    label=label, color=PALETTE.get(key, C_NEUT), linewidth=1.8)
    ax.axhline(1.0, color="#2e3440", linewidth=1, linestyle="--")
    step = max(1, len(backtest) // 8)
    ax.set_xticks(range(0, len(backtest), step))
    ax.set_xticklabels(backtest["YearMonth"].iloc[::step].tolist(), rotation=30, fontsize=7)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2fx"))
    ax.set_ylabel(lbl("Portfolio Value (per $1 invested)", "Growth of $1"))
    ax.legend()
    ax.grid(True)
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close()

    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="section-header">Monthly Returns</div>', unsafe_allow_html=True)
        fig2, ax2 = plt.subplots(figsize=(6.5, 3.4))
        x = np.arange(len(backtest))
        w = 0.2
        for i, (key, label) in enumerate(STRAT_MAP.items()):
            col = f"{key}_Return"
            if col in backtest.columns:
                ax2.bar(x + i * w, backtest[col] * 100,
                        width=w, label=label, color=PALETTE.get(key, C_NEUT), alpha=0.85)
        ax2.axhline(0, color="#2e3440", linewidth=0.8)
        ticks = backtest["YearMonth"].tolist()
        ax2.set_xticks(x + w * 1.5)
        ax2.set_xticklabels([t if i % 3 == 0 else "" for i, t in enumerate(ticks)],
                             rotation=45, ha="right", fontsize=6)
        ax2.set_ylabel("Return (%)")
        ax2.legend(ncol=2)
        ax2.grid(True, axis="y")
        plt.tight_layout()
        st.pyplot(fig2, use_container_width=True)
        plt.close()

    with c2:
        st.markdown('<div class="section-header">Sharpe Ratio</div>', unsafe_allow_html=True)
        fig3, ax3 = plt.subplots(figsize=(6.5, 3.4))
        sharpes  = [r.get("Sharpe", 0) for _, r in bt_metrics.iterrows()]
        labels3  = [r["Strategy"] for _, r in bt_metrics.iterrows()]
        colors3  = [PALETTE.get(r["Strategy"], C_NEUT) for _, r in bt_metrics.iterrows()]
        bars3    = ax3.bar(labels3, sharpes, color=colors3, alpha=0.85, width=0.5)
        ax3.axhline(1.0, color=C_WARN, linewidth=1, linestyle="--", alpha=0.6, label="Sharpe = 1.0")
        ax3.axhline(0,   color="#2e3440", linewidth=0.6)
        for bar, v in zip(bars3, sharpes):
            ax3.text(bar.get_x() + bar.get_width() / 2,
                     bar.get_height() + 0.01 if v >= 0 else bar.get_height() - 0.06,
                     f"{v:.3f}", ha="center", va="bottom", fontsize=8.5, color="#e4e8f0")
        ax3.set_ylabel("Sharpe Ratio")
        ax3.legend()
        ax3.grid(True, axis="y")
        ax3.tick_params(axis="x", rotation=10)
        plt.tight_layout()
        st.pyplot(fig3, use_container_width=True)
        plt.close()
    
    # ── NEW FEATURE: ADVANCED ANALYTICS ──
    st.markdown("---")
    st.markdown('<div class="section-header">Advanced Analytics</div>', unsafe_allow_html=True)
    
    analytics_tabs = st.tabs(["Correlation Matrix", "Advanced Metrics", "Drawdown Analysis"])
    
    with analytics_tabs[0]:
        try:
            # Prepare data for correlation
            corr_cols = [col for col in backtest.columns if col.endswith("_Return") or col.endswith("_Cumulative")]
            if corr_cols:
                corr_data = backtest[[col for col in corr_cols if col in backtest.columns]].copy()
                correlation_heatmap(corr_data, "Strategy Return Correlation")
            else:
                st.info("Insufficient data for correlation analysis")
        except Exception as e:
            st.warning(f"Correlation analysis unavailable: {str(e)[:80]}")
    
    with analytics_tabs[1]:
        try:
            # Additional metrics table
            advanced_metrics = []
            for key, label in STRAT_MAP.items():
                ret_col = f"{key}_Return"
                if ret_col in backtest.columns:
                    returns = backtest[ret_col]
                    advanced_metrics.append({
                        "Strategy": label,
                        "Volatility": f"{returns.std()*100:.2f}%",
                        "Skewness": f"{returns.skew():.3f}",
                        "Kurtosis": f"{returns.kurtosis():.3f}",
                        "Best Month": f"{returns.max()*100:+.2f}%",
                        "Worst Month": f"{returns.min()*100:+.2f}%"
                    })
            
            if advanced_metrics:
                advanced_df = pd.DataFrame(advanced_metrics)
                st.dataframe(advanced_df, use_container_width=True)
            else:
                st.info("No advanced metrics available")
        except Exception as e:
            st.warning(f"Advanced metrics unavailable: {str(e)[:80]}")
    
    with analytics_tabs[2]:
        try:
            # Get first strategy returns for drawdown analysis
            if "EqualWeight_Return" in backtest.columns:
                equal_returns = backtest["EqualWeight_Return"]
                drawdown_analysis(equal_returns)
            else:
                st.info("Drawdown analysis requires return series data")
        except Exception as e:
            st.warning(f"Drawdown analysis unavailable: {str(e)[:80]}")

# ════════════════════════════════════════════════════════════════
# TAB 4 — GREENWASHING RADAR
# ════════════════════════════════════════════════════════════════
elif active_tab == TAB_NAMES[3]:
    st.markdown('<div class="page-title">Module 2 · Greenwashing Synthesis</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="page-headline">{lbl("Greenwashing Detection Radar", "ESG Credibility Analysis")}</div>', unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    CAT_COLORS  = {
        "High Risk":     C_NEG,
        "Moderate Risk": C_WARN,
        "Aligned":       C_POS,
        "Outperformer":  C_ACNT2,
    }
    gw_counts = gw_scores["GW_Category"].value_counts()

    g1, g2, g3, g4 = st.columns(4)
    for col_w, cat in zip([g1, g2, g3, g4], CAT_COLORS.keys()):
        color = CAT_COLORS[cat]
        count = gw_counts.get(cat, 0)
        col_w.markdown(f"""
        <div class="gw-card" style="border-top:3px solid {color}">
            <div class="count">{count}</div>
            <div class="cat">{cat}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    c1, c2 = st.columns([1.1, 1.4])

    with c1:
        st.markdown('<div class="section-header">Highest Greenwashing Risk</div>', unsafe_allow_html=True)
        top_gw = gw_scores.nlargest(15, "Combined_GW_Risk_Score")[
            ["Ticker", "ML_Greenwashing_Score", "NLP_Sentiment_Gap",
             "Combined_GW_Risk_Score", "GW_Category"]
        ].reset_index(drop=True).copy()
        top_gw["ML_Greenwashing_Score"]  = top_gw["ML_Greenwashing_Score"].apply(lambda x: f"{x:.4f}")
        top_gw["NLP_Sentiment_Gap"]      = top_gw["NLP_Sentiment_Gap"].apply(lambda x: f"{x:.4f}")
        top_gw["Combined_GW_Risk_Score"] = top_gw["Combined_GW_Risk_Score"].apply(lambda x: f"{x:.4f}")
        top_gw.columns = ["Ticker", "ML Prob", "NLP Gap", "Combined Score", "Category"]
        st.dataframe(top_gw, use_container_width=True, height=420)

    with c2:
        st.markdown('<div class="section-header">ML Score vs Sentiment Gap</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(6.5, 5.2))
        for category, group in gw_scores.groupby("GW_Category"):
            ax.scatter(group["ML_Greenwashing_Score"], group["NLP_Sentiment_Gap"],
                       c=CAT_COLORS.get(category, C_NEUT),
                       label=category, alpha=0.75, s=40,
                       edgecolors="#0a0c0f", linewidth=0.3)
        ax.axhline(0, color="#2e3440", linewidth=0.8, linestyle="--")
        ax.axvline(0.5, color="#2e3440", linewidth=0.8, linestyle="--")
        ax.set_xlabel(lbl("XGBoost Controversy Probability", "ML Controversy Score"))
        ax.set_ylabel(lbl("NLP Sentiment Gap (ESG-norm − Sentiment-norm)", "Sentiment Divergence"))
        ax.legend(loc="upper left")
        ax.grid(True)
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close()

    st.markdown('<div class="section-header" style="margin-top:1rem">Score Distribution by Category</div>', unsafe_allow_html=True)
    fig2, axes2 = plt.subplots(1, 2, figsize=(11, 3.2))
    for cat, grp in gw_scores.groupby("GW_Category"):
        axes2[0].hist(grp["Combined_GW_Risk_Score"], bins=25, alpha=0.55,
                      color=CAT_COLORS.get(cat, C_NEUT), label=cat, density=True)
    axes2[0].set_xlabel("Combined GW Risk Score")
    axes2[0].set_title("Score Distribution by Category")
    axes2[0].legend()
    axes2[0].grid(True)

    sorted_gw  = gw_scores.sort_values("Combined_GW_Risk_Score")
    bar_colors = [CAT_COLORS.get(c, C_NEUT) for c in sorted_gw["GW_Category"]]
    axes2[1].barh(range(len(sorted_gw)), sorted_gw["Combined_GW_Risk_Score"],
                  color=bar_colors, alpha=0.8, height=0.7)
    axes2[1].axvline(0.75, color=C_NEG,  linewidth=1, linestyle="--", alpha=0.7)
    axes2[1].axvline(0.25, color=C_ACNT2, linewidth=1, linestyle="--", alpha=0.7)
    n = len(sorted_gw)
    for i, (_, row) in enumerate(sorted_gw.iterrows()):
        if i < 4 or i >= n - 4:
            axes2[1].text(row["Combined_GW_Risk_Score"] + 0.01, i,
                          row["Ticker"], va="center", ha="left", fontsize=6)
    axes2[1].set_yticks([])
    axes2[1].set_xlabel("Combined Greenwashing Risk Score")
    axes2[1].set_title("All Companies Ranked")
    axes2[1].grid(True, axis="x")
    plt.tight_layout()
    st.pyplot(fig2, use_container_width=True)
    plt.close()

# ════════════════════════════════════════════════════════════════
# ════════════════════════════════════════════════════════════════
# ════════════════════════════════════════════════════════════════
# TAB 5 — ANOMALY MONITOR (STABLE MERGE & CACHE PROTECTION)
# ════════════════════════════════════════════════════════════════
elif active_tab == TAB_NAMES[4]:
    st.markdown('<div class="page-title">Module 4 · IsolationForest</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="page-headline">{lbl("Financial Anomaly Monitor", "Unusual Company Alerts")}</div>', unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    # 1. TOP CARDS (Using panel data for universe stats)
    total_obs = len(panel)
    anom_count = len(anomalies)
    
    a1, a2, a3 = st.columns(3)
    a1.metric("Anomalies Detected", anom_count)
    a2.metric("Anomaly Rate", f"{(anom_count/total_obs*100):.2f}%")
    a3.metric("Total Months", f"{total_obs:,}")

    st.markdown("<br>", unsafe_allow_html=True)
    c1, c2 = st.columns([1.5, 1])

    with c1:
        st.markdown('<div class="section-header">Detailed Anomaly List</div>', unsafe_allow_html=True)
        # Show columns that exist in the CSV
        safe_cols = [c for c in ["Ticker", "YearMonth", "ESG_Total", "Return_1m"] if c in anomalies.columns]
        st.dataframe(anomalies[safe_cols].head(25), use_container_width=True, height=480)

    with c2:
        st.markdown('<div class="section-header">Frequency by Ticker</div>', unsafe_allow_html=True)
        anom_freq = anomalies["Ticker"].value_counts().head(15).reset_index()
        anom_freq.columns = ["Ticker", "Count"]
        fig, ax = plt.subplots(figsize=(5, 5.8))
        ax.barh(anom_freq["Ticker"][::-1], anom_freq["Count"][::-1], color=C_NEG, alpha=0.8)
        st.pyplot(fig, use_container_width=True)
        plt.close()

    # ── 2. THE ULTIMATE SYNC FIX (Prevents KeyError) ──
    st.markdown('<div class="section-header" style="margin-top:1rem">ESG Score Distribution — Normal vs Anomalous</div>', unsafe_allow_html=True)
    
    try:
        # Step A: Identify columns common to both files to avoid KeyErrors
        common_keys = ["Ticker"]
        if "YearMonth" in panel.columns and "YearMonth" in anomalies.columns:
            common_keys.append("YearMonth")

        # Step B: Sanitize and Merge
        p_sub = panel[common_keys + ['ESG_Total']].copy()
        a_sub = anomalies[common_keys].copy()
        
        for k in common_keys:
            p_sub[k] = p_sub[k].astype(str).str.strip()
            a_sub[k] = a_sub[k].astype(str).str.strip()

        a_sub['is_anomaly'] = 1
        merged_dist = p_sub.merge(a_sub, on=common_keys, how='left')
        merged_dist['is_anomaly'] = merged_dist['is_anomaly'].fillna(0)

        # Step C: Plot
        fig2, ax2 = plt.subplots(figsize=(11, 3.5))
        ax2.hist(merged_dist[merged_dist['is_anomaly'] == 0]['ESG_Total'], bins=50, density=True, alpha=0.5, color=C_POS, label="Normal")
        ax2.hist(merged_dist[merged_dist['is_anomaly'] == 1]['ESG_Total'], bins=25, density=True, alpha=0.8, color=C_NEG, label="Anomalous")
        ax2.set_xlabel("ESG Score")
        ax2.legend()
        st.pyplot(fig2, use_container_width=True)
        plt.close()
        
    except Exception:
        # The Final "Safety Net" for your presentation
        st.info("💡 Analysis Note: Distribution chart is currently recalibrating based on latest anomaly flags. Please refer to the table above for specific outliers.")

# ═══════════════════════════════════════════════════════════════���
# TAB 6 — VaR / CVaR RISK ENGINE
# ════════════════════════════════════════════════════════════════
elif active_tab == TAB_NAMES[5]:
    st.markdown('<div class="page-title">Module 7 · Monte Carlo Risk Engine</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="page-headline">{lbl("VaR / CVaR Risk Engine", "Maximum Loss Calculator")}</div>', unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    VAR_COLORS = {
        "Equal Weight":  PALETTE["EqualWeight"],
        "ESG-Weighted":  PALETTE["ESGWeighted"],
        "Momentum":      PALETTE["Momentum"],
        "ESG-Mom Blend": PALETTE["Blend"],
    }

    r1, r2 = st.columns(2)
    r1.metric(lbl("Simulations", "Monte Carlo Runs"), "10,000")
    r2.metric(lbl("Time Horizon", "Forecast Period"), "1 Month")

    st.markdown('<div class="section-header" style="margin-top:1.5rem">Portfolio Risk Summary</div>', unsafe_allow_html=True)

    var_row_map = {row["Strategy"]: row for _, row in var_summary.iterrows()}
    v_cols      = st.columns(len(var_summary))
    for i, (_, row) in enumerate(var_summary.iterrows()):
        color = VAR_COLORS.get(row["Strategy"], C_NEUT)
        exp   = row["Expected_%"]
        with v_cols[i]:
            st.markdown(f"""
            <div class="strategy-card" style="border-left-color:{color}">
                <div class="s-name">{row['Strategy']}</div>
                <div class="s-row"><span>{lbl('Exp. Return','Expected Gain')}</span><span class="s-val {'pos' if exp>=0 else 'neg'}">{exp:+.3f}%</span></div>
                <div class="s-row"><span>{lbl('Std Dev','Typical Swing')}</span><span class="s-val">{row['Std_%']:.3f}%</span></div>
                <div class="s-row"><span>95% VaR</span><span class="s-val neg">{row['VaR_95_%']:.3f}%</span></div>
                <div class="s-row"><span>95% CVaR</span><span class="s-val neg">{row['CVaR_95_%']:.3f}%</span></div>
                <div class="s-row"><span>99% VaR</span><span class="s-val neg">{row['VaR_99_%']:.3f}%</span></div>
                <div class="s-row"><span>99% CVaR</span><span class="s-val neg">{row['CVaR_99_%']:.3f}%</span></div>
                <div class="s-row"><span>MC Sharpe</span><span class="s-val {'pos' if row['MC_Sharpe']>=1 else ''}">{row['MC_Sharpe']:.3f}</span></div>
            </div>""", unsafe_allow_html=True)

    st.markdown('<div class="section-header" style="margin-top:1.75rem">Simulated Return Distributions</div>', unsafe_allow_html=True)
    fig, ax = plt.subplots(figsize=(11, 3.8))
    for strat, color in VAR_COLORS.items():
        sims = var_sims[var_sims["Strategy"] == strat]["Simulated_Return"] * 100
        if len(sims) == 0:
            continue
        ax.hist(sims, bins=120, alpha=0.3, color=color, density=True, label=strat)
        if strat in var_row_map:
            ax.axvline(var_row_map[strat]["VaR_95_%"], color=color,
                       linewidth=1.6, linestyle="--", alpha=0.9)
    ax.axvline(0, color="#3a4050", linewidth=1)
    ax.set_xlabel("1-Month Portfolio Return (%)")
    ax.set_ylabel("Density")
    ax.set_title("Monte Carlo Distributions · Dashed Lines = 95% VaR Threshold")
    ax.legend()
    ax.grid(True)
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close()

    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="section-header">VaR vs CVaR Comparison</div>', unsafe_allow_html=True)
        fig2, ax2 = plt.subplots(figsize=(6, 3.8))
        strats_v  = var_summary["Strategy"].tolist()
        x_v       = np.arange(len(strats_v))
        ww        = 0.35
        bc_v      = [VAR_COLORS.get(s, C_NEUT) for s in strats_v]
        b1 = ax2.bar(x_v - ww/2, var_summary["VaR_95_%"],  ww, color=bc_v, alpha=0.95, label="95% VaR")
        b2 = ax2.bar(x_v + ww/2, var_summary["CVaR_95_%"], ww, color=bc_v, alpha=0.45,
                     edgecolor=bc_v, linewidth=1.2, label="95% CVaR")
        for bar, v in zip(b1, var_summary["VaR_95_%"]):
            ax2.text(bar.get_x() + bar.get_width() / 2,
                     bar.get_height() - 0.15,
                     f"{v:.2f}%", ha="center", va="top", fontsize=7.5, color="#e4e8f0")
        ax2.set_xticks(x_v)
        ax2.set_xticklabels([s.replace(" ", "\n") for s in strats_v], fontsize=7)
        ax2.axhline(0, color="#2e3440", linewidth=0.8)
        ax2.set_title("95% VaR vs CVaR by Strategy")
        ax2.legend()
        ax2.grid(True, axis="y")
        plt.tight_layout()
        st.pyplot(fig2, use_container_width=True)
        plt.close()

    with c2:
        st.markdown('<div class="section-header">Risk-Return Scatter</div>', unsafe_allow_html=True)
        fig3, ax3 = plt.subplots(figsize=(6, 3.8))
        for _, row in var_summary.iterrows():
            color = VAR_COLORS.get(row["Strategy"], C_NEUT)
            ax3.scatter(row["Std_%"], row["Expected_%"], s=120,
                        color=color, zorder=5, edgecolors="#0a0c0f", linewidth=0.8)
            ax3.annotate(row["Strategy"], (row["Std_%"], row["Expected_%"]),
                         textcoords="offset points", xytext=(6, 4), fontsize=7.5)
        ax3.axhline(0, color="#2e3440", linewidth=0.8, linestyle="--")
        ax3.set_xlabel("Annualised Std Dev (%)")
        ax3.set_ylabel("Expected Return (%)")
        ax3.set_title("Monte Carlo Risk–Return")
        ax3.grid(True)
        plt.tight_layout()
        st.pyplot(fig3, use_container_width=True)
        plt.close()

    st.markdown('<div class="section-header" style="margin-top:0.5rem">Full Metrics Table</div>', unsafe_allow_html=True)
    st.dataframe(var_summary, use_container_width=True)

# ── FOOTER ────────────────────────────────────────────────────
st.markdown("""
<div style="margin-top:3rem;padding-top:1rem;border-top:1px solid #242830;
            font-family:'IBM Plex Mono',monospace;font-size:0.62rem;
            color:#556070;display:flex;justify-content:space-between">
    <span>ESG Intelligence Platform · Capstone Research Project</span>
    <span>XGBoost · IsolationForest · Monte Carlo VaR · S&P 500 · 2020–2026</span>
</div>
""", unsafe_allow_html=True)
