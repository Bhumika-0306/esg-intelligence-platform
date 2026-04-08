"""
Constants for ESG Intelligence Platform
Color palettes, risk labels, strategy mappings, and configuration defaults
"""

# ── COLOR PALETTE ────────────────────────────────────────────
COLOR_SCHEME = {
    "bg":        "#0a0c0f",
    "bg2":       "#111318",
    "bg3":       "#181c22",
    "border":    "#242830",
    "border2":   "#2e3440",
    "text":      "#e4e8f0",
    "text2":     "#8892a4",
    "text3":     "#556070",
    "accent":    "#00d4a8",
    "accent2":   "#0099cc",
    "warn":      "#f5a623",
    "danger":    "#e84855",
    "positive":  "#00c48c",
    "negative":  "#e84855",
    "neutral":   "#8892a4",
}

# ── STRATEGY COLORS ──────────────────────────────────────────
STRATEGY_PALETTE = {
    "EqualWeight": "#556070",
    "ESGWeighted": "#00d4a8",
    "Momentum":    "#0099cc",
    "Blend":       "#f5a623",
}

# ── RISK LABELS & COLORS ────────────────────────────────────
RISK_LABELS = {
    0: "LOW RISK",
    1: "MEDIUM RISK",
    2: "HIGH RISK"
}

RISK_COLORS = {
    0: COLOR_SCHEME["positive"],
    1: COLOR_SCHEME["warn"],
    2: COLOR_SCHEME["negative"]
}

# ── GREENWASHING CATEGORIES ─────────────────────────────────
GW_CATEGORIES = {
    "HIGH": ("High Greenwashing Risk", COLOR_SCHEME["danger"]),
    "MEDIUM": ("Medium Greenwashing Risk", COLOR_SCHEME["warn"]),
    "LOW": ("Low Greenwashing Risk", COLOR_SCHEME["positive"]),
}

# ── MATPLOTLIB DARK THEME ───────────────────────────────────
MATPLOTLIB_THEME = {
    "figure.facecolor":    "#111318",
    "axes.facecolor":      "#111318",
    "axes.edgecolor":      "#242830",
    "axes.labelcolor":     "#8892a4",
    "axes.titlecolor":     "#e4e8f0",
    "xtick.color":         "#556070",
    "ytick.color":         "#556070",
    "text.color":          "#8892a4",
    "grid.color":          "#1e2229",
    "grid.linestyle":      "-",
    "grid.linewidth":      0.6,
    "axes.spines.top":     False,
    "axes.spines.right":   False,
    "axes.titlesize":      9,
    "axes.titleweight":    "600",
    "axes.labelsize":      8,
    "xtick.labelsize":     7,
    "ytick.labelsize":     7,
    "legend.fontsize":     8,
    "legend.framealpha":   0.15,
    "legend.edgecolor":    "#2e3440",
    "legend.facecolor":    "#111318",
    "figure.dpi":          130,
    "font.family":         "monospace",
}

# ── DATA PATHS ───────────────────────────────────────────────
DATA_PATHS = {
    "panel": "data/dynamic_panel.csv",
    "esg_scores": "data/final_esg_scores.csv",
    "ticker_summary": "data/ticker_summary.csv",
    "gw_scores": "data/greenwashing_scores.csv",
    "backtest": "data/backtest_monthly_returns.csv",
    "bt_metrics": "data/backtest_metrics.csv",
    "anomalies": "data/detected_anomalies.csv",
    "ci_preds": "data/esg_predictions_with_ci.csv",
    "var_summary": "data/var_cvar_summary.csv",
    "var_sims": "data/var_simulated_returns.csv",
}

# ── MODEL PATHS ──────────────────────────────────────────────
MODEL_PATHS = {
    "return": "models/model_return_predictor.pkl",
    "gw_model": "models/esg_controversy_model.pkl",
    "risk_clf": "models/model_risk_classifier.pkl",
    "anomaly": "models/model_anomaly_detector.pkl",
    "feat_cols": "models/feature_cols_m1.pkl",
    "gw_feats": "models/esg_features.pkl",
}

# ── FEATURE CONFIGURATIONS ───────────────────────────────────
BACKTESTING_STRATEGIES = ["EqualWeight", "ESGWeighted", "Momentum", "Blend"]
MONTE_CARLO_ITERATIONS = 10000
VaR_CONFIDENCE_LEVEL = 0.95
CVaR_CONFIDENCE_LEVEL = 0.95
ANOMALY_CONTAMINATION = 0.05

# ── UI CONSTANTS ─────────────────────────────────────────────
MAX_TICKERS_COMPARISON = 5
CHART_HEIGHT_DEFAULT = 3.8
CHART_WIDTH_DEFAULT = 10
SECTION_PADDING = 1.5
