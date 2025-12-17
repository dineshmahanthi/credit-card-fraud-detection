"""
Data loading utilities for Credit Card Fraud Detection.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Optional

from config import (
    DATASET_PATH,
    RAW_DATA_DIR,
    ALL_FEATURES,
    TARGET_COLUMN,
    RANDOM_STATE,
)


def load_dataset(filepath: Optional[Path] = None) -> pd.DataFrame:
    """
    Load the credit card fraud dataset from CSV.
    
    Args:
        filepath: Path to the CSV file. If None, uses default path from config.
        
    Returns:
        DataFrame containing the dataset.
        
    Raises:
        FileNotFoundError: If the dataset file doesn't exist.
    """
    if filepath is None:
        filepath = DATASET_PATH
    
    filepath = Path(filepath)
    
    if not filepath.exists():
        raise FileNotFoundError(
            f"Dataset not found at {filepath}.\n"
            f"Please download from: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud\n"
            f"And place the file at: {DATASET_PATH}"
        )
    
    print(f"Loading dataset from {filepath}...")
    df = pd.read_csv(filepath)
    print(f"Loaded {len(df):,} transactions.")
    
    return df


def generate_synthetic_data(
    n_samples: int = 10000,
    fraud_ratio: float = 0.017,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """
    Generate synthetic credit card transaction data for testing.
    
    This creates data with similar statistical properties to the real dataset,
    useful for testing the pipeline without the actual Kaggle data.
    
    Args:
        n_samples: Total number of transactions to generate.
        fraud_ratio: Proportion of fraudulent transactions (default ~1.7%).
        random_state: Random seed for reproducibility.
        
    Returns:
        DataFrame with synthetic transaction data.
    """
    np.random.seed(random_state)
    
    n_fraud = int(n_samples * fraud_ratio)
    n_legit = n_samples - n_fraud
    
    print(f"Generating synthetic data: {n_legit:,} legitimate, {n_fraud:,} fraudulent...")
    
    # Generate Time feature (seconds elapsed, roughly 2 days)
    time_legit = np.random.uniform(0, 172800, n_legit)
    time_fraud = np.random.uniform(0, 172800, n_fraud)
    
    # Generate Amount feature (log-normal distribution)
    amount_legit = np.random.lognormal(mean=3.5, sigma=1.5, size=n_legit)
    amount_fraud = np.random.lognormal(mean=4.0, sigma=2.0, size=n_fraud)  # Slightly different
    
    # Generate V1-V28 PCA features (standard normal with different means for fraud)
    v_features_legit = np.random.randn(n_legit, 28)
    v_features_fraud = np.random.randn(n_fraud, 28)
    
    # Add some separation between classes in key features
    # V1, V2, V3 tend to be more negative for fraud
    v_features_fraud[:, 0] -= 2.5  # V1
    v_features_fraud[:, 1] += 1.5  # V2
    v_features_fraud[:, 2] -= 2.0  # V3
    v_features_fraud[:, 3] += 1.0  # V4
    v_features_fraud[:, 9] -= 1.5  # V10
    v_features_fraud[:, 11] += 1.0  # V12
    v_features_fraud[:, 13] -= 1.2  # V14
    v_features_fraud[:, 16] -= 1.0  # V17
    
    # Combine legitimate transactions
    legit_data = np.column_stack([
        time_legit,
        amount_legit,
        v_features_legit,
        np.zeros(n_legit)  # Class = 0
    ])
    
    # Combine fraudulent transactions
    fraud_data = np.column_stack([
        time_fraud,
        amount_fraud,
        v_features_fraud,
        np.ones(n_fraud)  # Class = 1
    ])
    
    # Merge and shuffle
    all_data = np.vstack([legit_data, fraud_data])
    np.random.shuffle(all_data)
    
    # Create DataFrame
    columns = ["Time", "Amount"] + [f"V{i}" for i in range(1, 29)] + ["Class"]
    df = pd.DataFrame(all_data, columns=columns)
    
    # Ensure Class is integer
    df["Class"] = df["Class"].astype(int)
    
    print(f"Generated {len(df):,} synthetic transactions.")
    print(f"Fraud rate: {df['Class'].mean()*100:.2f}%")
    
    return df


def get_features_and_target(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Split DataFrame into features (X) and target (y).
    
    Args:
        df: DataFrame with all columns.
        
    Returns:
        Tuple of (X, y) where X is features DataFrame and y is target Series.
    """
    feature_cols = [col for col in ALL_FEATURES if col in df.columns]
    
    X = df[feature_cols].copy()
    y = df[TARGET_COLUMN].copy()
    
    return X, y


def get_dataset_info(df: pd.DataFrame) -> dict:
    """
    Get summary statistics about the dataset.
    
    Args:
        df: The dataset DataFrame.
        
    Returns:
        Dictionary with dataset statistics.
    """
    n_total = len(df)
    n_fraud = df[TARGET_COLUMN].sum()
    n_legit = n_total - n_fraud
    
    info = {
        "total_transactions": n_total,
        "fraudulent_transactions": int(n_fraud),
        "legitimate_transactions": int(n_legit),
        "fraud_percentage": round(n_fraud / n_total * 100, 4),
        "n_features": len([c for c in df.columns if c != TARGET_COLUMN]),
        "missing_values": df.isnull().sum().sum(),
    }
    
    return info


def print_dataset_info(df: pd.DataFrame) -> None:
    """
    Print formatted dataset information.
    
    Args:
        df: The dataset DataFrame.
    """
    info = get_dataset_info(df)
    
    print("\n" + "=" * 50)
    print("DATASET INFORMATION")
    print("=" * 50)
    print(f"Total Transactions:      {info['total_transactions']:,}")
    print(f"Legitimate Transactions: {info['legitimate_transactions']:,} ({100 - info['fraud_percentage']:.2f}%)")
    print(f"Fraudulent Transactions: {info['fraudulent_transactions']:,} ({info['fraud_percentage']:.2f}%)")
    print(f"Number of Features:      {info['n_features']}")
    print(f"Missing Values:          {info['missing_values']}")
    print("=" * 50 + "\n")


if __name__ == "__main__":
    # Test with synthetic data
    df = generate_synthetic_data(n_samples=5000)
    print_dataset_info(df)
    
    X, y = get_features_and_target(df)
    print(f"Features shape: {X.shape}")
    print(f"Target shape: {y.shape}")
