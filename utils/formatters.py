"""
Formatting utilities for ESG Intelligence Platform
Number formatting, color coding, and label helpers
"""

from utils.constants import COLOR_SCHEME, RISK_LABELS, RISK_COLORS, GW_CATEGORIES


def format_percentage(value, decimals=2):
    """Format a decimal value as percentage string."""
    try:
        return f"{float(value) * 100:.{decimals}f}%"
    except:
        return "N/A"


def format_number(value, decimals=2):
    """Format a number with specified decimal places."""
    try:
        return f"{float(value):.{decimals}f}"
    except:
        return "N/A"


def format_currency(value, decimals=2):
    """Format a number as currency."""
    try:
        return f"${float(value):.{decimals}f}"
    except:
        return "N/A"


def format_large_number(value):
    """Format large numbers with K/M/B suffixes."""
    try:
        val = float(value)
        if val >= 1e9:
            return f"${val/1e9:.2f}B"
        elif val >= 1e6:
            return f"${val/1e6:.2f}M"
        elif val >= 1e3:
            return f"${val/1e3:.2f}K"
        else:
            return f"${val:.2f}"
    except:
        return "N/A"


def get_color_for_value(value, reverse=False):
    """
    Get color based on value sign.
    
    Args:
        value (float): Value to color
        reverse (bool): If True, invert positive/negative colors
    
    Returns:
        str: Hex color code
    """
    try:
        val = float(value)
        if reverse:
            if val > 0:
                return COLOR_SCHEME["negative"]
            elif val < 0:
                return COLOR_SCHEME["positive"]
        else:
            if val > 0:
                return COLOR_SCHEME["positive"]
            elif val < 0:
                return COLOR_SCHEME["negative"]
        return COLOR_SCHEME["neutral"]
    except:
        return COLOR_SCHEME["neutral"]


def get_risk_badge(risk_level):
    """
    Get color and label for risk level badge.
    
    Args:
        risk_level (int): Risk level (0, 1, 2)
    
    Returns:
        tuple: (label, color)
    """
    label = RISK_LABELS.get(int(risk_level), "UNKNOWN")
    color = RISK_COLORS.get(int(risk_level), COLOR_SCHEME["neutral"])
    return label, color


def get_gw_category(score):
    """
    Get greenwashing category based on score.
    
    Args:
        score (float): Greenwashing score (0-100)
    
    Returns:
        tuple: (category_name, color)
    """
    try:
        score = float(score)
        if score >= 66:
            return GW_CATEGORIES["HIGH"]
        elif score >= 33:
            return GW_CATEGORIES["MEDIUM"]
        else:
            return GW_CATEGORIES["LOW"]
    except:
        return GW_CATEGORIES["MEDIUM"]


def format_sentiment_badge(sentiment_score):
    """
    Format sentiment score as badge with color.
    
    Args:
        sentiment_score (float): Sentiment score (-1 to 1)
    
    Returns:
        tuple: (label, color)
    """
    try:
        score = float(sentiment_score)
        if score >= 0.3:
            return "POSITIVE", COLOR_SCHEME["positive"]
        elif score <= -0.3:
            return "NEGATIVE", COLOR_SCHEME["negative"]
        else:
            return "NEUTRAL", COLOR_SCHEME["neutral"]
    except:
        return "UNKNOWN", COLOR_SCHEME["text3"]


def format_anomaly_indicator(is_anomaly):
    """
    Format anomaly detection result.
    
    Args:
        is_anomaly (bool): Whether anomaly detected
    
    Returns:
        tuple: (label, color)
    """
    if is_anomaly:
        return "⚠️ ANOMALY DETECTED", COLOR_SCHEME["danger"]
    else:
        return "✓ NORMAL", COLOR_SCHEME["positive"]


def label_helper(expert_term, simple_term, is_beginner=False):
    """
    Provide simplified or expert labels based on user mode.
    
    Args:
        expert_term (str): Technical/expert terminology
        simple_term (str): Simple/beginner terminology
        is_beginner (bool): Whether user has beginner mode enabled
    
    Returns:
        str: Appropriate label based on mode
    """
    return simple_term if is_beginner else expert_term


def truncate_text(text, max_length=100):
    """Truncate text with ellipsis."""
    if isinstance(text, str) and len(text) > max_length:
        return text[:max_length] + "..."
    return text
