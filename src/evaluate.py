"""
Evaluation metrics and visualization for Credit Card Fraud Detection.
"""

import json
from pathlib import Path
from typing import Dict, Any, Optional, List
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    precision_recall_curve,
)

from config import (
    PLOTS_DIR,
    METRICS_DIR,
    TARGET_ACCURACY,
    TARGET_PRECISION,
    TARGET_RECALL,
    TARGET_F1,
    TARGET_ROC_AUC,
)


def calculate_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """
    Calculate comprehensive classification metrics.
    
    Args:
        y_true: True labels.
        y_pred: Predicted labels.
        y_prob: Predicted probabilities for positive class (optional).
        
    Returns:
        Dictionary of metric names and values.
    """
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1_score": f1_score(y_true, y_pred, zero_division=0),
    }
    
    if y_prob is not None:
        metrics["roc_auc"] = roc_auc_score(y_true, y_prob)
        metrics["pr_auc"] = average_precision_score(y_true, y_prob)
    
    # Confusion matrix values
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    metrics["true_positives"] = int(tp)
    metrics["true_negatives"] = int(tn)
    metrics["false_positives"] = int(fp)
    metrics["false_negatives"] = int(fn)
    
    # Additional metrics
    metrics["specificity"] = tn / (tn + fp) if (tn + fp) > 0 else 0
    metrics["fpr"] = fp / (fp + tn) if (fp + tn) > 0 else 0  # False Positive Rate
    
    return metrics


def print_metrics(metrics: Dict[str, float], model_name: str = "Model") -> None:
    """
    Print metrics in a formatted table.
    
    Args:
        metrics: Dictionary of metrics.
        model_name: Name of the model.
    """
    print(f"\n{'='*60}")
    print(f"📊 EVALUATION RESULTS: {model_name}")
    print("=" * 60)
    
    # Main metrics
    print(f"\n{'Metric':<20} {'Value':>10} {'Target':>10} {'Status':>10}")
    print("-" * 50)
    
    checks = [
        ("Accuracy", metrics.get("accuracy", 0), TARGET_ACCURACY),
        ("Precision", metrics.get("precision", 0), TARGET_PRECISION),
        ("Recall", metrics.get("recall", 0), TARGET_RECALL),
        ("F1 Score", metrics.get("f1_score", 0), TARGET_F1),
        ("ROC AUC", metrics.get("roc_auc", 0), TARGET_ROC_AUC),
    ]
    
    for name, value, target in checks:
        status = "✓" if value >= target else "✗"
        print(f"{name:<20} {value:>10.4f} {target:>10.2f} {status:>10}")
    
    # PR AUC (no target)
    if "pr_auc" in metrics:
        print(f"{'PR AUC':<20} {metrics['pr_auc']:>10.4f}")
    
    # Confusion matrix
    print(f"\n{'Confusion Matrix':}")
    print("-" * 30)
    print(f"True Positives:  {metrics.get('true_positives', 0):>6}")
    print(f"True Negatives:  {metrics.get('true_negatives', 0):>6}")
    print(f"False Positives: {metrics.get('false_positives', 0):>6}")
    print(f"False Negatives: {metrics.get('false_negatives', 0):>6}")
    print("=" * 60 + "\n")


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str = "Model",
    save_path: Optional[Path] = None,
) -> None:
    """
    Plot confusion matrix heatmap.
    
    Args:
        y_true: True labels.
        y_pred: Predicted labels.
        model_name: Name of the model.
        save_path: Path to save the plot.
    """
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Legitimate", "Fraud"],
        yticklabels=["Legitimate", "Fraud"],
    )
    plt.title(f"Confusion Matrix - {model_name}")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")
    
    plt.close()


def plot_roc_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    model_name: str = "Model",
    save_path: Optional[Path] = None,
) -> None:
    """
    Plot ROC curve.
    
    Args:
        y_true: True labels.
        y_prob: Predicted probabilities.
        model_name: Name of the model.
        save_path: Path to save the plot.
    """
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = roc_auc_score(y_true, y_prob)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC curve (AUC = {roc_auc:.4f})")
    plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--", label="Random")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve - {model_name}")
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")
    
    plt.close()


def plot_precision_recall_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    model_name: str = "Model",
    save_path: Optional[Path] = None,
) -> None:
    """
    Plot Precision-Recall curve.
    
    Args:
        y_true: True labels.
        y_prob: Predicted probabilities.
        model_name: Name of the model.
        save_path: Path to save the plot.
    """
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)
    
    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, color="green", lw=2, label=f"PR curve (AUC = {pr_auc:.4f})")
    plt.axhline(y=y_true.mean(), color="navy", linestyle="--", label=f"Baseline ({y_true.mean():.4f})")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"Precision-Recall Curve - {model_name}")
    plt.legend(loc="upper right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")
    
    plt.close()


def plot_all_curves(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    model_name: str = "Model",
    output_dir: Optional[Path] = None,
) -> None:
    """
    Generate all evaluation plots.
    
    Args:
        y_true: True labels.
        y_prob: Predicted probabilities.
        model_name: Name of the model.
        output_dir: Directory to save plots.
    """
    if output_dir is None:
        output_dir = PLOTS_DIR
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    y_pred = (y_prob >= 0.5).astype(int)
    safe_name = model_name.replace(" ", "_").lower()
    
    # Confusion Matrix
    plot_confusion_matrix(
        y_true, y_pred, model_name,
        save_path=output_dir / f"confusion_matrix_{safe_name}.png",
    )
    
    # ROC Curve
    plot_roc_curve(
        y_true, y_prob, model_name,
        save_path=output_dir / f"roc_curve_{safe_name}.png",
    )
    
    # PR Curve
    plot_precision_recall_curve(
        y_true, y_prob, model_name,
        save_path=output_dir / f"pr_curve_{safe_name}.png",
    )


def save_metrics(
    metrics: Dict[str, float],
    model_name: str,
    output_dir: Optional[Path] = None,
) -> Path:
    """
    Save metrics to JSON file.
    
    Args:
        metrics: Dictionary of metrics.
        model_name: Name of the model.
        output_dir: Directory to save metrics.
        
    Returns:
        Path to saved file.
    """
    if output_dir is None:
        output_dir = METRICS_DIR
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    safe_name = model_name.replace(" ", "_").lower()
    filepath = output_dir / f"metrics_{safe_name}.json"
    
    # Round floats for readability
    metrics_rounded = {
        k: round(v, 6) if isinstance(v, float) else v
        for k, v in metrics.items()
    }
    metrics_rounded["model_name"] = model_name
    
    with open(filepath, "w") as f:
        json.dump(metrics_rounded, f, indent=2)
    
    print(f"Saved: {filepath}")
    return filepath


def compare_models(
    results: Dict[str, Dict[str, float]],
    save_path: Optional[Path] = None,
) -> pd.DataFrame:
    """
    Compare metrics across multiple models.
    
    Args:
        results: Dictionary of {model_name: metrics}.
        save_path: Path to save comparison plot.
        
    Returns:
        DataFrame with comparison.
    """
    df = pd.DataFrame(results).T
    
    # Select key metrics
    key_metrics = ["accuracy", "precision", "recall", "f1_score", "roc_auc", "pr_auc"]
    df_display = df[[c for c in key_metrics if c in df.columns]]
    
    print("\n📊 MODEL COMPARISON")
    print("=" * 80)
    print(df_display.round(4).to_string())
    print("=" * 80)
    
    # Plot comparison
    if save_path or True:
        fig, ax = plt.subplots(figsize=(12, 6))
        
        x = np.arange(len(df_display.columns))
        width = 0.25
        multiplier = 0
        
        for model_name, row in df_display.iterrows():
            offset = width * multiplier
            ax.bar(x + offset, row.values, width, label=model_name)
            multiplier += 1
        
        ax.set_ylabel("Score")
        ax.set_title("Model Comparison")
        ax.set_xticks(x + width * (len(df_display) - 1) / 2)
        ax.set_xticklabels(df_display.columns)
        ax.legend(loc="lower right")
        ax.set_ylim(0, 1.1)
        ax.grid(True, alpha=0.3, axis="y")
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"Saved: {save_path}")
        
        plt.close()
    
    return df_display


def evaluate_model(
    model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    model_name: str = "Model",
    output_dir: Optional[Path] = None,
    save_plots: bool = True,
    save_metrics_file: bool = True,
) -> Dict[str, float]:
    """
    Full evaluation pipeline for a trained model.
    
    Args:
        model: Trained model or pipeline.
        X_test: Test features.
        y_test: Test labels.
        model_name: Name of the model.
        output_dir: Base directory for outputs.
        save_plots: Whether to save plots.
        save_metrics_file: Whether to save metrics JSON.
        
    Returns:
        Dictionary of metrics.
    """
    # Predictions
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    # Calculate metrics
    metrics = calculate_metrics(y_test, y_pred, y_prob)
    
    # Print results
    print_metrics(metrics, model_name)
    
    # Save plots
    if save_plots:
        plot_dir = Path(output_dir or PLOTS_DIR)
        plot_all_curves(y_test, y_prob, model_name, plot_dir)
    
    # Save metrics
    if save_metrics_file:
        metrics_dir = Path(output_dir or METRICS_DIR)
        save_metrics(metrics, model_name, metrics_dir)
    
    return metrics


if __name__ == "__main__":
    # Test evaluation functions
    np.random.seed(42)
    
    # Simulate predictions
    y_true = np.random.binomial(1, 0.1, 1000)
    y_prob = np.clip(y_true + np.random.randn(1000) * 0.3, 0, 1)
    y_pred = (y_prob >= 0.5).astype(int)
    
    metrics = calculate_metrics(y_true, y_pred, y_prob)
    print_metrics(metrics, "Test Model")
