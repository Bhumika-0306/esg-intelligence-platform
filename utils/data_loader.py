"""
Data loading and caching utilities for ESG Intelligence Platform
Handles efficient data access with error handling and validation
"""

import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
from utils.constants import DATA_PATHS, MODEL_PATHS


class DataLoadError(Exception):
    """Custom exception for data loading errors"""
    pass


@st.cache_data
def load_all_data():
    """
    Load all required datasets with comprehensive error handling.
    Uses Streamlit caching for performance optimization.
    
    Returns:
        tuple: (panel, esg_scores, ticker_sum, gw_scores, backtest, 
                bt_metrics, anomalies, ci_preds, var_summary, var_sims)
    
    Raises:
        DataLoadError: If any critical data file is missing or corrupted
    """
    data_cache = {}
    
    try:
        # Load all datasets with error handling
        for key, path in DATA_PATHS.items():
            try:
                data_cache[key] = pd.read_csv(path)
            except FileNotFoundError:
                raise DataLoadError(f"Data file not found: {path}")
            except pd.errors.ParserError:
                raise DataLoadError(f"Failed to parse CSV file: {path}")
            except Exception as e:
                raise DataLoadError(f"Error loading {path}: {str(e)}")
        
        return (
            data_cache["panel"],
            data_cache["esg_scores"],
            data_cache["ticker_summary"],
            data_cache["gw_scores"],
            data_cache["backtest"],
            data_cache["bt_metrics"],
            data_cache["anomalies"],
            data_cache["ci_preds"],
            data_cache["var_summary"],
            data_cache["var_sims"],
        )
    except DataLoadError as e:
        raise e
    except Exception as e:
        raise DataLoadError(f"Unexpected error loading data: {str(e)}")


@st.cache_resource
def load_all_models():
    """
    Load all trained models and feature configurations.
    Uses Streamlit resource caching for memory efficiency.
    
    Returns:
        dict: Dictionary containing all models and feature lists
    
    Raises:
        DataLoadError: If any model file is missing or corrupted
    """
    models = {}
    
    try:
        for key, path in MODEL_PATHS.items():
            try:
                models[key] = joblib.load(path)
            except FileNotFoundError:
                raise DataLoadError(f"Model file not found: {path}")
            except Exception as e:
                raise DataLoadError(f"Error loading model {path}: {str(e)}")
        
        return models
    except DataLoadError as e:
        raise e
    except Exception as e:
        raise DataLoadError(f"Unexpected error loading models: {str(e)}")


def get_ticker_esg(ticker_input, esg_scores):
    """
    Retrieve ESG data for a specific ticker with validation.
    
    Args:
        ticker_input (str): Ticker symbol to look up
        esg_scores (pd.DataFrame): ESG scores dataframe
    
    Returns:
        pd.DataFrame: Filtered ESG data for the ticker, or empty if not found
    """
    try:
        return esg_scores[esg_scores["Ticker"] == ticker_input.upper().strip()]
    except Exception as e:
        raise DataLoadError(f"Error filtering ESG data for {ticker_input}: {str(e)}")


def validate_data_columns(df, required_columns, context=""):
    """
    Validate that a dataframe contains required columns.
    
    Args:
        df (pd.DataFrame): Dataframe to validate
        required_columns (list): List of required column names
        context (str): Context description for error messages
    
    Returns:
        bool: True if all columns present
    
    Raises:
        DataLoadError: If required columns are missing
    """
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise DataLoadError(f"Missing columns in {context}: {', '.join(missing)}")
    return True


def safe_get_value(df, row_idx, col_name, default=0):
    """
    Safely retrieve a value from a dataframe with default fallback.
    
    Args:
        df (pd.DataFrame): Dataframe to access
        row_idx (int): Row index
        col_name (str): Column name
        default: Default value if column/row doesn't exist
    
    Returns:
        Value from dataframe or default
    """
    try:
        if col_name in df.columns and row_idx < len(df):
            val = df.iloc[row_idx][col_name]
            return val if pd.notna(val) else default
        return default
    except:
        return default


def get_sector_tickers(ticker_input, ticker_summary):
    """
    Get list of tickers in same sector as input ticker for peer comparison.
    
    Args:
        ticker_input (str): Reference ticker
        ticker_summary (pd.DataFrame): Ticker summary dataframe
    
    Returns:
        list: List of tickers in same sector (excluding input ticker)
    """
    try:
        reference = ticker_summary[ticker_summary["Ticker"] == ticker_input.upper()]
        if reference.empty or "Sector" not in reference.columns:
            return []
        
        sector = reference.iloc[0]["Sector"]
        sector_tickers = ticker_summary[
            (ticker_summary["Sector"] == sector) & 
            (ticker_summary["Ticker"] != ticker_input.upper())
        ]["Ticker"].tolist()
        
        return sector_tickers[:10]  # Limit to 10 peers
    except Exception as e:
        return []
