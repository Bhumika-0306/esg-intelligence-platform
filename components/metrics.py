"""
Reusable metric card components for ESG Intelligence Platform
Standardized display of key metrics across all tabs
"""

import streamlit as st
from utils.constants import COLOR_SCHEME
from utils.formatters import format_percentage, format_number, get_color_for_value


def metric_card(label, value, delta=None, delta_label="", context="", 
                color=None, formatted=False, cols_count=1, container=None):
    """
    Display a standardized metric card.
    
    Args:
        label (str): Metric label
        value: Metric value
        delta: Change value
        delta_label (str): Label for delta (e.g., "vs last period")
        context (str): Additional context text
        color (str): Override color hex code
        formatted (bool): Whether value is already formatted
        cols_count (int): Number of columns to span
        container: Streamlit container to place metric in
    """
    if color is None:
        if isinstance(delta, (int, float)):
            color = get_color_for_value(delta)
        else:
            color = COLOR_SCHEME["text"]
    
    metric_html = f"""
    <div class="stat-card" style="border-left: 3px solid {color}">
        <div class="label">{label}</div>
        <div class="value" style="color: {color}">{value}</div>
        {f'<div class="sub">{delta_label}</div>' if delta_label else ''}
        {f'<div class="sub">{context}</div>' if context else ''}
    </div>
    """
    
    if container:
        container.markdown(metric_html, unsafe_allow_html=True)
    else:
        st.markdown(metric_html, unsafe_allow_html=True)


def display_metric_row(metrics, columns=None):
    """
    Display multiple metrics in a row.
    
    Args:
        metrics (list): List of metric dictionaries with keys:
                       (label, value, delta, delta_label, context, color)
        columns (int): Number of columns. If None, auto-determine from metric count.
    """
    if columns is None:
        columns = min(len(metrics), 5)
    
    cols = st.columns(columns)
    
    for idx, metric in enumerate(metrics):
        col_idx = idx % columns
        with cols[col_idx]:
            metric_card(
                label=metric.get("label", ""),
                value=metric.get("value", "N/A"),
                delta=metric.get("delta"),
                delta_label=metric.get("delta_label", ""),
                context=metric.get("context", ""),
                color=metric.get("color"),
            )


def display_risk_badge(risk_level, risk_label, risk_color):
    """Display risk classification badge."""
    badge_html = f"""
    <span class="badge" style="background: {risk_color}20; color: {risk_color}; border: 1px solid {risk_color}">
        {risk_label}
    </span>
    """
    st.markdown(badge_html, unsafe_allow_html=True)


def display_status_indicator(status_text, is_positive=True, inline=False):
    """
    Display a status indicator with checkmark or warning.
    
    Args:
        status_text (str): Status message
        is_positive (bool): Whether status is positive/good
        inline (bool): Whether to display inline or as block
    """
    icon = "✓" if is_positive else "⚠️"
    color = COLOR_SCHEME["positive"] if is_positive else COLOR_SCHEME["danger"]
    
    indicator_html = f"""
    <span style="color: {color}; font-weight: 600;">{icon} {status_text}</span>
    """
    
    if inline:
        st.markdown(indicator_html, unsafe_allow_html=True)
    else:
        st.markdown(f"<p>{indicator_html}</p>", unsafe_allow_html=True)


def section_header(title, subtitle=""):
    """
    Display a section header with optional subtitle.
    
    Args:
        title (str): Section title
        subtitle (str): Optional subtitle
    """
    st.markdown(f'<div class="section-header">{title}</div>', unsafe_allow_html=True)
    if subtitle:
        st.markdown(f"<p style='color: var(--text2); margin: -0.8rem 0 0.5rem 0; font-size: 0.85rem;'>{subtitle}</p>", 
                   unsafe_allow_html=True)


def info_card(title, content, icon="ℹ️"):
    """
    Display an information card.
    
    Args:
        title (str): Card title
        content (str): Card content
        icon (str): Icon/emoji for card
    """
    card_html = f"""
    <div style="background: var(--bg2); border: 1px solid var(--border); border-radius: 4px; padding: 1rem; margin: 0.5rem 0;">
        <div style="font-weight: 600; margin-bottom: 0.5rem;">{icon} {title}</div>
        <div style="color: var(--text2); font-size: 0.85rem; line-height: 1.5;">{content}</div>
    </div>
    """
    st.markdown(card_html, unsafe_allow_html=True)
