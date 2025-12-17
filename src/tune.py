"""
Hyperparameter Tuning for Credit Card Fraud Detection Models.
Uses RandomizedSearchCV for efficient hyperparameter optimization.
"""

import argparse
import sys
import warnings
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import make_scorer, f1_score, recall_score, precision_score
from scipy.stats import uniform, randint, loguniform

warnings.filterwarnings('ignore')

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from config import RANDOM_STATE, MODELS_DIR, RAW_DATA_DIR, METRICS_DIR
from data_loader import load_dataset, get_features_and_target
from preprocessing import split_data, DataPreprocessor

try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False


def get_param_distributions():
    """Get parameter distributions for each model."""
    param_dists = {
        'logistic_regression': {
            'C': loguniform(0.001, 100),
            'penalty': ['l1', 'l2'],
            'solver': ['saga'],
            'max_iter': [1000, 2000, 3000],
            'class_weight': ['balanced', {0: 1, 1: 10}, {0: 1, 1: 50}],
        },
        'random_forest': {
            'n_estimators': randint(50, 300),
            'max_depth': [5, 10, 15, 20, None],
            'min_samples_split': randint(2, 20),
            'min_samples_leaf': randint(1, 10),
            'max_features': ['sqrt', 'log2', 0.3, 0.5],
            'class_weight': ['balanced', 'balanced_subsample'],
            'bootstrap': [True],
        },
        'xgboost': {
            'n_estimators': randint(50, 300),
            'max_depth': randint(3, 12),
            'learning_rate': loguniform(0.01, 0.3),
            'min_child_weight': randint(1, 10),
            'subsample': uniform(0.6, 0.4),
            'colsample_bytree': uniform(0.6, 0.4),
            'gamma': uniform(0, 0.5),
            'scale_pos_weight': [1, 10, 50, 100],
        }
    }
    return param_dists


def get_base_models():
    """Get base model instances."""
    models = {
        'logistic_regression': LogisticRegression(random_state=RANDOM_STATE),
        'random_forest': RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
    }
    
    if HAS_XGBOOST:
        models['xgboost'] = XGBClassifier(
            random_state=RANDOM_STATE,
            use_label_encoder=False,
            eval_metric='logloss',
            n_jobs=-1
        )
    
    return models


def tune_model(model, param_dist, X_train, y_train, n_iter=30, cv=5, scoring='f1'):
    """
    Tune a single model using RandomizedSearchCV.
    
    Args:
        model: Base model instance
        param_dist: Parameter distribution dictionary
        X_train: Training features
        y_train: Training labels
        n_iter: Number of parameter settings sampled
        cv: Number of cross-validation folds
        scoring: Scoring metric
    
    Returns:
        RandomizedSearchCV object with results
    """
    print(f"\n{'='*60}")
    print(f"Tuning {model.__class__.__name__}...")
    print(f"{'='*60}")
    
    # Use stratified k-fold for imbalanced data
    cv_strategy = StratifiedKFold(n_splits=cv, shuffle=True, random_state=RANDOM_STATE)
    
    # Custom scorers for fraud detection
    scorers = {
        'f1': make_scorer(f1_score),
        'recall': make_scorer(recall_score),
        'precision': make_scorer(precision_score),
    }
    
    search = RandomizedSearchCV(
        estimator=model,
        param_distributions=param_dist,
        n_iter=n_iter,
        cv=cv_strategy,
        scoring=scorers,
        refit='f1',  # Optimize for F1 score
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=1,
        return_train_score=True,
    )
    
    search.fit(X_train, y_train)
    
    print(f"\nBest Parameters:")
    for param, value in search.best_params_.items():
        print(f"  {param}: {value}")
    
    print(f"\nBest Cross-Validation Scores:")
    print(f"  F1 Score: {search.cv_results_['mean_test_f1'][search.best_index_]:.4f}")
    print(f"  Recall: {search.cv_results_['mean_test_recall'][search.best_index_]:.4f}")
    print(f"  Precision: {search.cv_results_['mean_test_precision'][search.best_index_]:.4f}")
    
    return search


def main():
    parser = argparse.ArgumentParser(description="Hyperparameter Tuning for Fraud Detection")
    parser.add_argument('--models', nargs='+', choices=['lr', 'rf', 'xgb', 'all'], default=['all'])
    parser.add_argument('--n-iter', type=int, default=30, help='Number of parameter combinations to try')
    parser.add_argument('--cv', type=int, default=5, help='Number of CV folds')
    parser.add_argument('--sample-size', type=int, default=50000, help='Sample size for faster tuning')
    args = parser.parse_args()
    
    print("="*70)
    print("HYPERPARAMETER TUNING - Credit Card Fraud Detection")
    print("="*70)
    
    # Load data
    print("\n📊 Loading dataset...")
    data_path = RAW_DATA_DIR / "creditcard.csv"
    df = load_dataset(data_path)
    
    # Sample for faster tuning if needed
    if len(df) > args.sample_size:
        print(f"📉 Sampling {args.sample_size:,} rows for faster tuning...")
        # Stratified sampling to maintain class balance
        fraud = df[df['Class'] == 1]
        legit = df[df['Class'] == 0].sample(n=args.sample_size - len(fraud), random_state=RANDOM_STATE)
        df = pd.concat([fraud, legit]).sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)
    
    X, y = get_features_and_target(df)
    X_train, X_test, y_train, y_test = split_data(X, y, validation_size=None)
    
    # Preprocess
    preprocessor = DataPreprocessor()
    X_train_scaled = preprocessor.fit_transform(X_train)
    X_test_scaled = preprocessor.transform(X_test)
    
    print(f"\n📈 Training set: {len(X_train):,} samples")
    print(f"📈 Test set: {len(X_test):,} samples")
    print(f"📈 Fraud ratio in train: {y_train.mean()*100:.2f}%")
    
    # Determine which models to tune
    model_map = {'lr': 'logistic_regression', 'rf': 'random_forest', 'xgb': 'xgboost'}
    if 'all' in args.models:
        models_to_tune = list(model_map.values())
    else:
        models_to_tune = [model_map[m] for m in args.models]
    
    # Get base models and param distributions
    base_models = get_base_models()
    param_dists = get_param_distributions()
    
    # Store results
    results = {}
    best_models = {}
    
    # Tune each model
    for model_name in models_to_tune:
        if model_name not in base_models:
            print(f"\n⚠️ Skipping {model_name} (not available)")
            continue
            
        search = tune_model(
            base_models[model_name],
            param_dists[model_name],
            X_train_scaled,
            y_train,
            n_iter=args.n_iter,
            cv=args.cv
        )
        
        results[model_name] = {
            'best_params': search.best_params_,
            'best_f1': search.cv_results_['mean_test_f1'][search.best_index_],
            'best_recall': search.cv_results_['mean_test_recall'][search.best_index_],
            'best_precision': search.cv_results_['mean_test_precision'][search.best_index_],
        }
        best_models[model_name] = search.best_estimator_
    
    # Evaluate best models on test set
    print("\n" + "="*70)
    print("FINAL EVALUATION ON TEST SET")
    print("="*70)
    
    from sklearn.metrics import classification_report, accuracy_score
    
    for model_name, model in best_models.items():
        y_pred = model.predict(X_test_scaled)
        acc = accuracy_score(y_test, y_pred)
        
        print(f"\n📊 {model_name.upper()}")
        print("-" * 40)
        print(classification_report(y_test, y_pred, target_names=['Legitimate', 'Fraud']))
        print(f"Accuracy: {acc*100:.2f}%")
        
        # Save tuned model
        model_path = MODELS_DIR / f"model_{model_name}_tuned.joblib"
        joblib.dump(model, model_path)
        print(f"✅ Saved: {model_path}")
    
    # Save tuning results
    results_path = METRICS_DIR / "tuning_results.json"
    
    # Convert numpy types for JSON serialization
    def convert_types(obj):
        if isinstance(obj, (np.integer, np.floating)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: convert_types(v) for k, v in obj.items()}
        return obj
    
    with open(results_path, 'w') as f:
        json.dump(convert_types(results), f, indent=2)
    
    print(f"\n✅ Tuning results saved to: {results_path}")
    
    # Find overall best model
    if results:
        best_model_name = max(results, key=lambda x: results[x]['best_f1'])
        print(f"\n🏆 BEST MODEL: {best_model_name.upper()}")
        print(f"   F1 Score: {results[best_model_name]['best_f1']:.4f}")
        print(f"   Recall: {results[best_model_name]['best_recall']:.4f}")
        print(f"   Precision: {results[best_model_name]['best_precision']:.4f}")
    
    print("\n" + "="*70)
    print("✅ HYPERPARAMETER TUNING COMPLETE!")
    print("="*70)


if __name__ == "__main__":
    main()
