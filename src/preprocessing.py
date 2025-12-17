"""
Data preprocessing utilities for Credit Card Fraud Detection.
"""

import pandas as pd
import numpy as np
from typing import Tuple, Optional
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.model_selection import train_test_split

from config import (
    RANDOM_STATE,
    TEST_SIZE,
    VALIDATION_SIZE,
    PCA_FEATURES,
)


class DataPreprocessor:
    """
    Handles all data preprocessing steps for the fraud detection pipeline.
    """
    
    def __init__(
        self,
        scale_amount: bool = True,
        scale_time: bool = True,
        use_robust_scaler: bool = False,
    ):
        """
        Initialize the preprocessor.
        
        Args:
            scale_amount: Whether to scale the Amount feature.
            scale_time: Whether to scale the Time feature.
            use_robust_scaler: Use RobustScaler instead of StandardScaler.
        """
        self.scale_amount = scale_amount
        self.scale_time = scale_time
        self.use_robust_scaler = use_robust_scaler
        
        ScalerClass = RobustScaler if use_robust_scaler else StandardScaler
        
        self.amount_scaler = ScalerClass() if scale_amount else None
        self.time_scaler = ScalerClass() if scale_time else None
        
        self._is_fitted = False
    
    def fit(self, X: pd.DataFrame) -> "DataPreprocessor":
        """
        Fit the preprocessor on training data.
        
        Args:
            X: Training features DataFrame.
            
        Returns:
            Self for method chaining.
        """
        if self.scale_amount and "Amount" in X.columns:
            self.amount_scaler.fit(X[["Amount"]])
        
        if self.scale_time and "Time" in X.columns:
            self.time_scaler.fit(X[["Time"]])
        
        self._is_fitted = True
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform features using fitted scalers.
        
        Args:
            X: Features DataFrame to transform.
            
        Returns:
            Transformed DataFrame.
        """
        if not self._is_fitted:
            raise RuntimeError("Preprocessor must be fitted before transform.")
        
        X_transformed = X.copy()
        
        if self.scale_amount and "Amount" in X.columns:
            X_transformed["Amount"] = self.amount_scaler.transform(X[["Amount"]])
        
        if self.scale_time and "Time" in X.columns:
            X_transformed["Time"] = self.time_scaler.transform(X[["Time"]])
        
        return X_transformed
    
    def fit_transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Fit and transform in one step.
        
        Args:
            X: Features DataFrame.
            
        Returns:
            Transformed DataFrame.
        """
        return self.fit(X).transform(X)


def check_missing_values(df: pd.DataFrame) -> pd.Series:
    """
    Check for missing values in the DataFrame.
    
    Args:
        df: DataFrame to check.
        
    Returns:
        Series with missing value counts per column.
    """
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    
    if len(missing) == 0:
        print("✓ No missing values found.")
    else:
        print(f"⚠ Missing values found in {len(missing)} columns:")
        print(missing)
    
    return missing


def check_duplicates(df: pd.DataFrame) -> int:
    """
    Check for duplicate rows in the DataFrame.
    
    Args:
        df: DataFrame to check.
        
    Returns:
        Number of duplicate rows.
    """
    n_duplicates = df.duplicated().sum()
    
    if n_duplicates == 0:
        print("✓ No duplicate rows found.")
    else:
        print(f"⚠ Found {n_duplicates} duplicate rows.")
    
    return n_duplicates


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove duplicate rows from DataFrame.
    
    Args:
        df: DataFrame to clean.
        
    Returns:
        DataFrame without duplicates.
    """
    n_before = len(df)
    df_clean = df.drop_duplicates()
    n_after = len(df_clean)
    
    print(f"Removed {n_before - n_after} duplicate rows.")
    return df_clean


def detect_outliers_iqr(
    df: pd.DataFrame,
    column: str,
    multiplier: float = 1.5,
) -> pd.Series:
    """
    Detect outliers using the IQR method.
    
    Args:
        df: DataFrame containing the column.
        column: Column name to check.
        multiplier: IQR multiplier for bounds (default 1.5).
        
    Returns:
        Boolean Series indicating outliers (True = outlier).
    """
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    
    lower_bound = Q1 - multiplier * IQR
    upper_bound = Q3 + multiplier * IQR
    
    outliers = (df[column] < lower_bound) | (df[column] > upper_bound)
    
    return outliers


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = TEST_SIZE,
    validation_size: Optional[float] = VALIDATION_SIZE,
    random_state: int = RANDOM_STATE,
    stratify: bool = True,
) -> Tuple:
    """
    Split data into train, validation, and test sets.
    
    Args:
        X: Features DataFrame.
        y: Target Series.
        test_size: Proportion for test set.
        validation_size: Proportion for validation set (from training).
        random_state: Random seed.
        stratify: Whether to use stratified splitting.
        
    Returns:
        Tuple of (X_train, X_val, X_test, y_train, y_val, y_test) if validation_size
        or (X_train, X_test, y_train, y_test) if validation_size is None.
    """
    stratify_col = y if stratify else None
    
    # First split: train+val vs test
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_col,
    )
    
    if validation_size is None or validation_size == 0:
        print(f"Split: Train={len(X_temp)}, Test={len(X_test)}")
        return X_temp, X_test, y_temp, y_test
    
    # Second split: train vs validation
    val_ratio = validation_size / (1 - test_size)
    stratify_temp = y_temp if stratify else None
    
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp,
        test_size=val_ratio,
        random_state=random_state,
        stratify=stratify_temp,
    )
    
    print(f"Split: Train={len(X_train)}, Validation={len(X_val)}, Test={len(X_test)}")
    print(f"Train fraud rate: {y_train.mean()*100:.2f}%")
    print(f"Test fraud rate: {y_test.mean()*100:.2f}%")
    
    return X_train, X_val, X_test, y_train, y_val, y_test


def preprocess_pipeline(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    X_val: Optional[pd.DataFrame] = None,
) -> Tuple:
    """
    Apply full preprocessing pipeline to train and test data.
    
    Args:
        X_train: Training features.
        X_test: Test features.
        X_val: Validation features (optional).
        
    Returns:
        Tuple of preprocessed (X_train, X_test) or (X_train, X_val, X_test).
    """
    preprocessor = DataPreprocessor()
    
    # Fit on training data only
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)
    
    if X_val is not None:
        X_val_processed = preprocessor.transform(X_val)
        return X_train_processed, X_val_processed, X_test_processed, preprocessor
    
    return X_train_processed, X_test_processed, preprocessor


if __name__ == "__main__":
    # Test preprocessing
    from data_loader import generate_synthetic_data, get_features_and_target
    
    df = generate_synthetic_data(n_samples=1000)
    X, y = get_features_and_target(df)
    
    # Check data quality
    check_missing_values(df)
    check_duplicates(df)
    
    # Split data
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)
    
    # Preprocess
    X_train_p, X_val_p, X_test_p, preprocessor = preprocess_pipeline(X_train, X_test, X_val)
    
    print(f"\nPreprocessed training data shape: {X_train_p.shape}")
    print(f"Amount mean after scaling: {X_train_p['Amount'].mean():.4f}")
    print(f"Amount std after scaling: {X_train_p['Amount'].std():.4f}")
