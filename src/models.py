"""
Model definitions for Credit Card Fraud Detection.
"""

from typing import Dict, Any, Optional, Tuple
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

from config import (
    RANDOM_STATE,
    LOGISTIC_REGRESSION_PARAMS,
    RANDOM_FOREST_PARAMS,
    XGBOOST_PARAMS,
    SMOTE_PARAMS,
)


def get_logistic_regression(
    params: Optional[Dict[str, Any]] = None,
) -> LogisticRegression:
    """
    Create a Logistic Regression classifier.
    
    Args:
        params: Optional custom parameters.
        
    Returns:
        LogisticRegression instance.
    """
    if params is None:
        params = LOGISTIC_REGRESSION_PARAMS
    
    return LogisticRegression(**params)


def get_random_forest(
    params: Optional[Dict[str, Any]] = None,
) -> RandomForestClassifier:
    """
    Create a Random Forest classifier.
    
    Args:
        params: Optional custom parameters.
        
    Returns:
        RandomForestClassifier instance.
    """
    if params is None:
        params = RANDOM_FOREST_PARAMS
    
    return RandomForestClassifier(**params)


def get_xgboost(params: Optional[Dict[str, Any]] = None):
    """
    Create an XGBoost classifier.
    
    Args:
        params: Optional custom parameters.
        
    Returns:
        XGBClassifier instance.
    """
    try:
        from xgboost import XGBClassifier
    except ImportError:
        raise ImportError("XGBoost is not installed. Run: pip install xgboost")
    
    if params is None:
        params = XGBOOST_PARAMS.copy()
        # Remove deprecated parameter if present
        params.pop("use_label_encoder", None)
    
    return XGBClassifier(**params)


def create_pipeline(
    model,
    use_scaler: bool = True,
    use_smote: bool = False,
    smote_params: Optional[Dict[str, Any]] = None,
) -> Pipeline:
    """
    Create a full ML pipeline with optional scaling and SMOTE.
    
    Args:
        model: The classifier to use.
        use_scaler: Whether to include StandardScaler.
        use_smote: Whether to include SMOTE for oversampling.
        smote_params: Optional custom SMOTE parameters.
        
    Returns:
        Scikit-learn Pipeline.
    """
    steps = []
    
    if use_scaler:
        steps.append(("scaler", StandardScaler()))
    
    if use_smote:
        if smote_params is None:
            smote_params = SMOTE_PARAMS
        steps.append(("smote", SMOTE(**smote_params)))
        # Use imbalanced-learn pipeline for SMOTE
        steps.append(("classifier", model))
        return ImbPipeline(steps)
    
    steps.append(("classifier", model))
    return Pipeline(steps)


def get_all_models(
    use_smote: bool = False,
    include_xgboost: bool = True,
) -> Dict[str, Pipeline]:
    """
    Get dictionary of all available model pipelines.
    
    Args:
        use_smote: Whether to include SMOTE in pipelines.
        include_xgboost: Whether to include XGBoost model.
        
    Returns:
        Dictionary of {name: pipeline}.
    """
    models = {}
    
    # Logistic Regression
    models["Logistic Regression"] = create_pipeline(
        get_logistic_regression(),
        use_smote=use_smote,
    )
    
    # Random Forest
    models["Random Forest"] = create_pipeline(
        get_random_forest(),
        use_smote=use_smote,
    )
    
    # XGBoost (optional)
    if include_xgboost:
        try:
            models["XGBoost"] = create_pipeline(
                get_xgboost(),
                use_smote=use_smote,
            )
        except ImportError:
            print("XGBoost not available, skipping...")
    
    return models


def apply_smote(
    X: np.ndarray,
    y: np.ndarray,
    params: Optional[Dict[str, Any]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply SMOTE to balance the dataset.
    
    Args:
        X: Feature array.
        y: Target array.
        params: Optional SMOTE parameters.
        
    Returns:
        Tuple of (X_resampled, y_resampled).
    """
    if params is None:
        params = SMOTE_PARAMS
    
    smote = SMOTE(**params)
    X_resampled, y_resampled = smote.fit_resample(X, y)
    
    print(f"SMOTE applied: {len(y)} → {len(y_resampled)} samples")
    print(f"Original fraud rate: {y.mean()*100:.2f}%")
    print(f"Resampled fraud rate: {y_resampled.mean()*100:.2f}%")
    
    return X_resampled, y_resampled


class ModelTrainer:
    """
    Wrapper class for training and managing models.
    """
    
    def __init__(
        self,
        model_name: str = "Logistic Regression",
        use_smote: bool = False,
    ):
        """
        Initialize the trainer.
        
        Args:
            model_name: Name of the model to use.
            use_smote: Whether to use SMOTE.
        """
        self.model_name = model_name
        self.use_smote = use_smote
        self.pipeline = None
        self._is_fitted = False
    
    def build(self) -> "ModelTrainer":
        """
        Build the model pipeline.
        """
        models = get_all_models(use_smote=self.use_smote)
        
        if self.model_name not in models:
            available = list(models.keys())
            raise ValueError(f"Model '{self.model_name}' not found. Available: {available}")
        
        self.pipeline = models[self.model_name]
        return self
    
    def fit(self, X, y) -> "ModelTrainer":
        """
        Train the model.
        """
        if self.pipeline is None:
            self.build()
        
        print(f"Training {self.model_name}...")
        self.pipeline.fit(X, y)
        self._is_fitted = True
        print(f"✓ {self.model_name} trained successfully.")
        
        return self
    
    def predict(self, X) -> np.ndarray:
        """
        Make predictions.
        """
        if not self._is_fitted:
            raise RuntimeError("Model must be fitted before prediction.")
        
        return self.pipeline.predict(X)
    
    def predict_proba(self, X) -> np.ndarray:
        """
        Get probability predictions.
        """
        if not self._is_fitted:
            raise RuntimeError("Model must be fitted before prediction.")
        
        return self.pipeline.predict_proba(X)


if __name__ == "__main__":
    # Test models
    from data_loader import generate_synthetic_data, get_features_and_target
    from preprocessing import split_data
    
    df = generate_synthetic_data(n_samples=2000)
    X, y = get_features_and_target(df)
    X_train, X_test, y_train, y_test = split_data(X, y, validation_size=None)
    
    # Test each model
    for model_name in ["Logistic Regression", "Random Forest"]:
        print(f"\n{'='*50}")
        trainer = ModelTrainer(model_name=model_name, use_smote=True)
        trainer.fit(X_train, y_train)
        
        y_pred = trainer.predict(X_test)
        accuracy = (y_pred == y_test).mean()
        print(f"Test Accuracy: {accuracy:.4f}")
