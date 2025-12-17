"""
Feature engineering for Credit Card Fraud Detection.
"""

import pandas as pd
import numpy as np
from typing import List, Optional


def create_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create time-based features from the Time column.
    
    The Time column represents seconds elapsed from the first transaction.
    We extract hour of day and other cyclical features.
    
    Args:
        df: DataFrame with 'Time' column.
        
    Returns:
        DataFrame with new time features added.
    """
    df = df.copy()
    
    if "Time" not in df.columns:
        return df
    
    # Convert seconds to hours (cyclical within 24 hours)
    hours = (df["Time"] / 3600) % 24
    
    # Hour of day (0-23)
    df["Hour"] = hours.astype(int)
    
    # Cyclical encoding of hour (sin/cos for continuity)
    df["Hour_sin"] = np.sin(2 * np.pi * hours / 24)
    df["Hour_cos"] = np.cos(2 * np.pi * hours / 24)
    
    # Is night time (between 11 PM and 6 AM)
    df["Is_Night"] = ((hours >= 23) | (hours <= 6)).astype(int)
    
    # Is business hours (9 AM - 5 PM)
    df["Is_Business_Hours"] = ((hours >= 9) & (hours <= 17)).astype(int)
    
    return df


def create_amount_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create amount-based features.
    
    Args:
        df: DataFrame with 'Amount' column.
        
    Returns:
        DataFrame with new amount features added.
    """
    df = df.copy()
    
    if "Amount" not in df.columns:
        return df
    
    # Log transformation (add 1 to handle zero amounts)
    df["Amount_Log"] = np.log1p(df["Amount"])
    
    # Amount bins (categorical)
    df["Amount_Bin"] = pd.cut(
        df["Amount"],
        bins=[0, 10, 50, 100, 500, 1000, float("inf")],
        labels=[0, 1, 2, 3, 4, 5],
    ).astype(int)
    
    # Is high value transaction (above 95th percentile in training)
    # Note: In production, threshold should be computed from training data
    threshold = df["Amount"].quantile(0.95)
    df["Is_High_Value"] = (df["Amount"] > threshold).astype(int)
    
    # Is zero amount
    df["Is_Zero_Amount"] = (df["Amount"] == 0).astype(int)
    
    return df


def create_pca_interaction_features(
    df: pd.DataFrame,
    top_n: int = 5,
) -> pd.DataFrame:
    """
    Create interaction features from top PCA components.
    
    Based on analysis of the dataset, V1, V2, V3, V4, V14, V17 are
    most important for fraud detection.
    
    Args:
        df: DataFrame with V1-V28 columns.
        top_n: Number of top features to use for interactions.
        
    Returns:
        DataFrame with interaction features added.
    """
    df = df.copy()
    
    # Most important V features for fraud detection
    important_features = ["V1", "V2", "V3", "V4", "V14", "V17"]
    available = [f for f in important_features if f in df.columns][:top_n]
    
    # Create pairwise interactions
    for i, f1 in enumerate(available):
        for f2 in available[i + 1:]:
            df[f"{f1}_{f2}_mult"] = df[f1] * df[f2]
    
    # Create squared features
    for f in available[:3]:  # Top 3 only
        df[f"{f}_squared"] = df[f] ** 2
    
    return df


def create_statistical_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create statistical aggregate features from V columns.
    
    Args:
        df: DataFrame with V1-V28 columns.
        
    Returns:
        DataFrame with statistical features added.
    """
    df = df.copy()
    
    v_columns = [f"V{i}" for i in range(1, 29) if f"V{i}" in df.columns]
    
    if not v_columns:
        return df
    
    v_data = df[v_columns]
    
    # Statistical aggregates
    df["V_Mean"] = v_data.mean(axis=1)
    df["V_Std"] = v_data.std(axis=1)
    df["V_Min"] = v_data.min(axis=1)
    df["V_Max"] = v_data.max(axis=1)
    df["V_Range"] = df["V_Max"] - df["V_Min"]
    df["V_Skew"] = v_data.skew(axis=1)
    
    # Count of extreme values (outside 2 std from mean)
    df["V_Extreme_Count"] = (np.abs(v_data) > 2).sum(axis=1)
    
    return df


def engineer_features(
    df: pd.DataFrame,
    include_time: bool = True,
    include_amount: bool = True,
    include_interactions: bool = True,
    include_statistics: bool = True,
) -> pd.DataFrame:
    """
    Apply full feature engineering pipeline.
    
    Args:
        df: Original DataFrame.
        include_time: Whether to create time features.
        include_amount: Whether to create amount features.
        include_interactions: Whether to create PCA interaction features.
        include_statistics: Whether to create statistical features.
        
    Returns:
        DataFrame with all engineered features.
    """
    df_engineered = df.copy()
    
    if include_time:
        df_engineered = create_time_features(df_engineered)
    
    if include_amount:
        df_engineered = create_amount_features(df_engineered)
    
    if include_interactions:
        df_engineered = create_pca_interaction_features(df_engineered)
    
    if include_statistics:
        df_engineered = create_statistical_features(df_engineered)
    
    print(f"Feature engineering complete: {df.shape[1]} → {df_engineered.shape[1]} features")
    
    return df_engineered


def get_feature_names(df: pd.DataFrame, exclude_target: bool = True) -> List[str]:
    """
    Get list of feature column names.
    
    Args:
        df: DataFrame.
        exclude_target: Whether to exclude the 'Class' column.
        
    Returns:
        List of feature names.
    """
    cols = list(df.columns)
    
    if exclude_target and "Class" in cols:
        cols.remove("Class")
    
    return cols


if __name__ == "__main__":
    # Test feature engineering
    from data_loader import generate_synthetic_data
    
    df = generate_synthetic_data(n_samples=1000)
    print(f"Original features: {df.shape[1]}")
    
    df_engineered = engineer_features(df)
    print(f"Engineered features: {df_engineered.shape[1]}")
    print(f"\nNew columns: {[c for c in df_engineered.columns if c not in df.columns]}")
