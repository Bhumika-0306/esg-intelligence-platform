"""
Model inference and prediction utilities for ESG Intelligence Platform
Handles XGBoost inference, risk classification, and anomaly detection
"""

import pandas as pd
import numpy as np
from utils.constants import RISK_LABELS, RISK_COLORS


class ModelError(Exception):
    """Custom exception for model-related errors"""
    pass


def predict_return(model, features_df, feature_cols):
    """
    Predict expected return using return predictor model.
    
    Args:
        model: XGBoost return prediction model
        features_df (pd.DataFrame): Features dataframe
        feature_cols (list): Expected feature columns for model
    
    Returns:
        float: Predicted return value
    
    Raises:
        ModelError: If prediction fails
    """
    try:
        X_input = features_df.reindex(columns=feature_cols, fill_value=0)
        prediction = float(model.predict(X_input)[0])
        return prediction
    except Exception as e:
        raise ModelError(f"Return prediction failed: {str(e)}")


def predict_risk_class(model, features_df, feature_cols):
    """
    Classify risk level (LOW/MEDIUM/HIGH) using risk classifier model.
    
    Args:
        model: XGBoost risk classification model
        features_df (pd.DataFrame): Features dataframe
        feature_cols (list): Expected feature columns for model
    
    Returns:
        tuple: (risk_level, risk_label, risk_color)
    
    Raises:
        ModelError: If classification fails
    """
    try:
        X_input = features_df.reindex(columns=feature_cols, fill_value=0)
        risk_pred = int(model.predict(X_input)[0])
        risk_prob = model.predict_proba(X_input)[0]
        
        risk_label = RISK_LABELS.get(risk_pred, "UNKNOWN")
        risk_color = RISK_COLORS.get(risk_pred, "#8892a4")
        
        return risk_pred, risk_label, risk_color, risk_prob
    except Exception as e:
        raise ModelError(f"Risk classification failed: {str(e)}")


def predict_greenwashing(model, features_df, feature_cols):
    """
    Predict greenwashing probability using controversy model.
    
    Args:
        model: XGBoost greenwashing detection model
        features_df (pd.DataFrame): Features dataframe
        feature_cols (list): Expected feature columns for model
    
    Returns:
        float: Greenwashing probability (0-1)
    
    Raises:
        ModelError: If prediction fails
    """
    try:
        X_input = features_df.reindex(columns=feature_cols, fill_value=0)
        gw_prob = float(model.predict_proba(X_input)[0][1])
        return gw_prob
    except Exception as e:
        raise ModelError(f"Greenwashing prediction failed: {str(e)}")


def detect_anomalies(model, features_df):
    """
    Detect anomalies using IsolationForest model.
    
    Args:
        model: IsolationForest anomaly detection model
        features_df (pd.DataFrame): Features dataframe
    
    Returns:
        tuple: (is_anomaly, anomaly_score)
    
    Raises:
        ModelError: If detection fails
    """
    try:
        prediction = int(model.predict(features_df)[0])
        score = float(model.score_samples(features_df)[0])
        
        # IsolationForest returns -1 for anomalies, 1 for normal
        is_anomaly = prediction == -1
        
        return is_anomaly, score
    except Exception as e:
        raise ModelError(f"Anomaly detection failed: {str(e)}")


def compute_prediction_intervals(model, features_df, feature_cols, confidence=0.95):
    """
    Compute prediction intervals for return predictions.
    
    Args:
        model: XGBoost model
        features_df (pd.DataFrame): Features dataframe
        feature_cols (list): Expected feature columns
        confidence (float): Confidence level (0-1)
    
    Returns:
        dict: {"point": prediction, "lower": lower_bound, "upper": upper_bound}
    """
    try:
        X_input = features_df.reindex(columns=feature_cols, fill_value=0)
        point_pred = float(model.predict(X_input)[0])
        
        # Use model's built-in uncertainty if available, otherwise use std estimate
        std_error = 0.05  # Placeholder for actual std estimation
        z_score = 1.96 if confidence == 0.95 else 2.576
        
        margin = std_error * z_score
        return {
            "point": point_pred,
            "lower": point_pred - margin,
            "upper": point_pred + margin,
            "confidence": confidence
        }
    except Exception as e:
        raise ModelError(f"Prediction interval computation failed: {str(e)}")


def prepare_features_for_inference(data_row, esg_data, volatility_data):
    """
    Prepare feature engineering from raw market and ESG data.
    
    Args:
        data_row (pd.Series): Market data row
        esg_data (pd.Series): ESG score data
        volatility_data (float): Calculated volatility
    
    Returns:
        pd.DataFrame: Prepared features
    """
    try:
        features = data_row.to_frame().T.copy()
        
        if esg_data is not None and not esg_data.empty:
            for col in esg_data.index:
                features[col] = esg_data[col]
        
        # Feature engineering
        features["ESG_Vol_Interaction"] = features.get("ESG_Total", 0) * volatility_data
        
        return features
    except Exception as e:
        raise ModelError(f"Feature preparation failed: {str(e)}")


def batch_predict_returns(model, features_list, feature_cols):
    """
    Predict returns for multiple tickers/periods.
    
    Args:
        model: XGBoost return prediction model
        features_list (list of pd.DataFrame): List of feature dataframes
        feature_cols (list): Expected feature columns
    
    Returns:
        list: Predictions for each input
    """
    try:
        predictions = []
        for features_df in features_list:
            X_input = features_df.reindex(columns=feature_cols, fill_value=0)
            pred = float(model.predict(X_input)[0])
            predictions.append(pred)
        return predictions
    except Exception as e:
        raise ModelError(f"Batch prediction failed: {str(e)}")
