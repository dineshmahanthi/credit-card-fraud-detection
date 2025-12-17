"""
Prediction/Inference script for Credit Card Fraud Detection.
"""

import argparse
import sys
from pathlib import Path
import joblib
import pandas as pd
import numpy as np

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from config import MODELS_DIR, ARTIFACTS_DIR


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Make predictions with trained fraud detection model"
    )
    
    parser.add_argument(
        "--model-path",
        type=str,
        required=True,
        help="Path to the trained model (.joblib file)",
    )
    
    parser.add_argument(
        "--input-csv",
        type=str,
        required=True,
        help="Path to input CSV file with transactions",
    )
    
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to save predictions CSV (default: predictions.csv in artifacts)",
    )
    
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Classification threshold (default: 0.5)",
    )
    
    parser.add_argument(
        "--preprocessor-path",
        type=str,
        default=None,
        help="Path to preprocessor (.joblib). If not provided, looks in same dir as model.",
    )
    
    return parser.parse_args()


def load_model(model_path: str):
    """
    Load a trained model from disk.
    
    Args:
        model_path: Path to the joblib file.
        
    Returns:
        Loaded model/pipeline.
    """
    model_path = Path(model_path)
    
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    
    print(f"Loading model from: {model_path}")
    model = joblib.load(model_path)
    print("✓ Model loaded successfully")
    
    return model


def load_preprocessor(preprocessor_path: str = None, model_dir: Path = None):
    """
    Load the preprocessor from disk.
    
    Args:
        preprocessor_path: Explicit path to preprocessor.
        model_dir: Directory containing the model (to find preprocessor).
        
    Returns:
        Preprocessor object or None.
    """
    if preprocessor_path:
        path = Path(preprocessor_path)
    elif model_dir:
        path = model_dir / "preprocessor.joblib"
    else:
        path = MODELS_DIR / "preprocessor.joblib"
    
    if path.exists():
        print(f"Loading preprocessor from: {path}")
        preprocessor = joblib.load(path)
        print("✓ Preprocessor loaded")
        return preprocessor
    
    print("⚠ No preprocessor found, using raw features")
    return None


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Prepare features for prediction.
    
    Ensures the DataFrame has the expected columns.
    
    Args:
        df: Input DataFrame.
        
    Returns:
        DataFrame with features only.
    """
    # Expected feature columns
    expected_cols = ["Time", "Amount"] + [f"V{i}" for i in range(1, 29)]
    
    # Check which columns are available
    available = [c for c in expected_cols if c in df.columns]
    missing = [c for c in expected_cols if c not in df.columns]
    
    if missing:
        print(f"⚠ Missing columns: {missing}")
    
    # Select only feature columns (exclude Class if present)
    X = df[available].copy()
    
    return X


def predict(
    model,
    X: pd.DataFrame,
    threshold: float = 0.5,
    preprocessor=None,
) -> pd.DataFrame:
    """
    Make predictions on input data.
    
    Args:
        model: Trained model/pipeline.
        X: Feature DataFrame.
        threshold: Classification threshold.
        preprocessor: Optional preprocessor to apply.
        
    Returns:
        DataFrame with predictions.
    """
    # Apply preprocessor if provided
    if preprocessor is not None:
        X = preprocessor.transform(X)
    
    # Get probabilities
    probabilities = model.predict_proba(X)[:, 1]
    
    # Apply threshold
    predictions = (probabilities >= threshold).astype(int)
    
    # Create results DataFrame
    results = pd.DataFrame({
        "fraud_probability": probabilities,
        "prediction": predictions,
        "is_fraud": predictions.astype(bool),
    })
    
    return results


def run_inference(args):
    """
    Main inference pipeline.
    
    Args:
        args: Parsed command line arguments.
    """
    print("\n" + "=" * 60)
    print("🔍 CREDIT CARD FRAUD DETECTION - INFERENCE")
    print("=" * 60)
    
    # Load model
    model = load_model(args.model_path)
    model_dir = Path(args.model_path).parent
    
    # Load preprocessor
    preprocessor = load_preprocessor(args.preprocessor_path, model_dir)
    
    # Load input data
    print(f"\nLoading input data: {args.input_csv}")
    df = pd.read_csv(args.input_csv)
    print(f"✓ Loaded {len(df):,} transactions")
    
    # Prepare features
    X = prepare_features(df)
    print(f"✓ Prepared {X.shape[1]} features")
    
    # Make predictions
    print(f"\nMaking predictions (threshold={args.threshold})...")
    results = predict(model, X, args.threshold, preprocessor)
    
    # Combine with original data
    output_df = pd.concat([df, results], axis=1)
    
    # Summary
    n_fraud = results["prediction"].sum()
    fraud_rate = n_fraud / len(results) * 100
    
    print("\n" + "-" * 40)
    print("📊 PREDICTION SUMMARY")
    print("-" * 40)
    print(f"Total Transactions:    {len(results):,}")
    print(f"Predicted Fraudulent:  {n_fraud:,} ({fraud_rate:.2f}%)")
    print(f"Predicted Legitimate:  {len(results) - n_fraud:,} ({100-fraud_rate:.2f}%)")
    print("-" * 40)
    
    # Show top fraud risks
    print("\n🚨 Top 10 Highest Fraud Risk Transactions:")
    top_fraud = output_df.nlargest(10, "fraud_probability")[
        ["fraud_probability", "prediction", "Amount"]
    ]
    print(top_fraud.to_string())
    
    # Save results
    output_path = args.output
    if output_path is None:
        output_path = ARTIFACTS_DIR / "predictions.csv"
    else:
        output_path = Path(output_path)
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_df.to_csv(output_path, index=False)
    print(f"\n✓ Predictions saved to: {output_path}")
    
    print("\n" + "=" * 60)
    print("✅ INFERENCE COMPLETE")
    print("=" * 60)
    
    return output_df


def predict_single(
    transaction: dict,
    model_path: str = None,
    threshold: float = 0.5,
) -> dict:
    """
    Predict fraud for a single transaction.
    
    Args:
        transaction: Dictionary with transaction features.
        model_path: Path to trained model.
        threshold: Classification threshold.
        
    Returns:
        Dictionary with prediction results.
    """
    if model_path is None:
        model_path = MODELS_DIR / "model_best.joblib"
    
    # Load model
    model = load_model(model_path)
    model_dir = Path(model_path).parent
    preprocessor = load_preprocessor(model_dir=model_dir)
    
    # Create DataFrame from transaction
    X = pd.DataFrame([transaction])
    X = prepare_features(X)
    
    # Apply preprocessor
    if preprocessor:
        X = preprocessor.transform(X)
    
    # Predict
    prob = model.predict_proba(X)[0, 1]
    pred = int(prob >= threshold)
    
    return {
        "fraud_probability": float(prob),
        "is_fraud": bool(pred),
        "threshold_used": threshold,
        "confidence": float(prob if pred else 1 - prob),
    }


if __name__ == "__main__":
    args = parse_args()
    run_inference(args)
