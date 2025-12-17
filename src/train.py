"""
Training pipeline for Credit Card Fraud Detection.
"""

import argparse
import sys
from pathlib import Path
from datetime import datetime
import joblib
import numpy as np
import pandas as pd

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from config import (
    RANDOM_STATE,
    MODELS_DIR,
    ARTIFACTS_DIR,
    PLOTS_DIR,
    METRICS_DIR,
)
from data_loader import (
    load_dataset,
    generate_synthetic_data,
    get_features_and_target,
    print_dataset_info,
)
from preprocessing import split_data, DataPreprocessor
from features import engineer_features
from models import get_all_models, ModelTrainer
from evaluate import evaluate_model, compare_models, save_metrics


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Train Credit Card Fraud Detection models"
    )
    
    parser.add_argument(
        "--data-path",
        type=str,
        default=None,
        help="Path to the dataset CSV file",
    )
    
    parser.add_argument(
        "--use-synthetic",
        action="store_true",
        help="Use synthetic data instead of real dataset",
    )
    
    parser.add_argument(
        "--synthetic-rows",
        type=int,
        default=10000,
        help="Number of rows for synthetic data (default: 10000)",
    )
    
    parser.add_argument(
        "--models",
        nargs="+",
        choices=["lr", "rf", "xgb", "all"],
        default=["all"],
        help="Models to train: lr (Logistic Regression), rf (Random Forest), xgb (XGBoost), all",
    )
    
    parser.add_argument(
        "--use-smote",
        action="store_true",
        help="Use SMOTE for oversampling minority class",
    )
    
    parser.add_argument(
        "--feature-engineering",
        action="store_true",
        help="Apply feature engineering",
    )
    
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Test set proportion (default: 0.2)",
    )
    
    parser.add_argument(
        "--random-state",
        type=int,
        default=RANDOM_STATE,
        help=f"Random seed (default: {RANDOM_STATE})",
    )
    
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory for artifacts",
    )
    
    return parser.parse_args()


def get_model_list(model_args: list) -> list:
    """Convert model arguments to full model names."""
    model_map = {
        "lr": "Logistic Regression",
        "rf": "Random Forest",
        "xgb": "XGBoost",
    }
    
    if "all" in model_args:
        return list(model_map.values())
    
    return [model_map[m] for m in model_args if m in model_map]


def train_pipeline(args):
    """
    Main training pipeline.
    
    Args:
        args: Parsed command line arguments.
    """
    print("\n" + "=" * 60)
    print("🚀 CREDIT CARD FRAUD DETECTION - TRAINING PIPELINE")
    print("=" * 60)
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Setup output directories
    output_dir = Path(args.output_dir) if args.output_dir else ARTIFACTS_DIR
    models_dir = output_dir / "models"
    plots_dir = output_dir / "plots"
    metrics_dir = output_dir / "metrics"
    
    for d in [models_dir, plots_dir, metrics_dir]:
        d.mkdir(parents=True, exist_ok=True)
    
    # =========================================================================
    # STEP 1: Load Data
    # =========================================================================
    print("\n📁 STEP 1: Loading Data")
    print("-" * 40)
    
    if args.use_synthetic:
        df = generate_synthetic_data(
            n_samples=args.synthetic_rows,
            random_state=args.random_state,
        )
    else:
        df = load_dataset(args.data_path)
    
    print_dataset_info(df)
    
    # =========================================================================
    # STEP 2: Feature Engineering (Optional)
    # =========================================================================
    if args.feature_engineering:
        print("\n🔧 STEP 2: Feature Engineering")
        print("-" * 40)
        df = engineer_features(df)
    
    # =========================================================================
    # STEP 3: Prepare Features and Target
    # =========================================================================
    print("\n📊 STEP 3: Preparing Features and Target")
    print("-" * 40)
    
    X, y = get_features_and_target(df)
    print(f"Features: {X.shape[1]} columns")
    print(f"Target distribution: {y.value_counts().to_dict()}")
    
    # =========================================================================
    # STEP 4: Split Data
    # =========================================================================
    print("\n✂️ STEP 4: Splitting Data")
    print("-" * 40)
    
    X_train, X_test, y_train, y_test = split_data(
        X, y,
        test_size=args.test_size,
        validation_size=None,
        random_state=args.random_state,
    )
    
    # =========================================================================
    # STEP 5: Preprocess Data
    # =========================================================================
    print("\n⚙️ STEP 5: Preprocessing")
    print("-" * 40)
    
    preprocessor = DataPreprocessor()
    X_train = preprocessor.fit_transform(X_train)
    X_test = preprocessor.transform(X_test)
    
    print("✓ Scaling applied to Amount and Time features")
    
    # Save preprocessor
    preprocessor_path = models_dir / "preprocessor.joblib"
    joblib.dump(preprocessor, preprocessor_path)
    print(f"✓ Preprocessor saved: {preprocessor_path}")
    
    # =========================================================================
    # STEP 6: Train Models
    # =========================================================================
    print("\n🧠 STEP 6: Training Models")
    print("-" * 40)
    
    model_names = get_model_list(args.models)
    print(f"Models to train: {model_names}")
    print(f"Using SMOTE: {args.use_smote}")
    
    results = {}
    trained_models = {}
    
    for model_name in model_names:
        print(f"\n{'='*50}")
        print(f"Training: {model_name}")
        print("=" * 50)
        
        try:
            trainer = ModelTrainer(
                model_name=model_name,
                use_smote=args.use_smote,
            )
            trainer.fit(X_train, y_train)
            
            # Evaluate
            metrics = evaluate_model(
                trainer.pipeline,
                X_test,
                y_test,
                model_name=model_name,
                output_dir=plots_dir,
                save_plots=True,
                save_metrics_file=True,
            )
            
            results[model_name] = metrics
            trained_models[model_name] = trainer.pipeline
            
            # Save model
            safe_name = model_name.replace(" ", "_").lower()
            model_path = models_dir / f"model_{safe_name}.joblib"
            joblib.dump(trainer.pipeline, model_path)
            print(f"✓ Model saved: {model_path}")
            
        except Exception as e:
            print(f"✗ Error training {model_name}: {e}")
    
    # =========================================================================
    # STEP 7: Compare Models
    # =========================================================================
    if len(results) > 1:
        print("\n📈 STEP 7: Model Comparison")
        print("-" * 40)
        
        comparison_df = compare_models(
            results,
            save_path=plots_dir / "model_comparison.png",
        )
    
    # =========================================================================
    # STEP 8: Select Best Model
    # =========================================================================
    print("\n🏆 STEP 8: Best Model Selection")
    print("-" * 40)
    
    # Select by F1 score (balance of precision and recall)
    best_model_name = max(results, key=lambda x: results[x].get("f1_score", 0))
    best_metrics = results[best_model_name]
    
    print(f"Best Model: {best_model_name}")
    print(f"  Accuracy:  {best_metrics['accuracy']:.4f}")
    print(f"  Precision: {best_metrics['precision']:.4f}")
    print(f"  Recall:    {best_metrics['recall']:.4f}")
    print(f"  F1 Score:  {best_metrics['f1_score']:.4f}")
    print(f"  ROC AUC:   {best_metrics.get('roc_auc', 'N/A')}")
    
    # Save best model separately
    best_model_path = models_dir / "model_best.joblib"
    joblib.dump(trained_models[best_model_name], best_model_path)
    print(f"\n✓ Best model saved: {best_model_path}")
    
    # =========================================================================
    # Summary
    # =========================================================================
    print("\n" + "=" * 60)
    print("✅ TRAINING COMPLETE")
    print("=" * 60)
    print(f"Finished at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"\nArtifacts saved to: {output_dir}")
    print(f"  - Models: {models_dir}")
    print(f"  - Plots:  {plots_dir}")
    print(f"  - Metrics: {metrics_dir}")
    
    return results, trained_models


if __name__ == "__main__":
    args = parse_args()
    train_pipeline(args)
