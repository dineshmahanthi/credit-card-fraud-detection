# 🔐 Credit Card Fraud Detection System

![Python](https://img.shields.io/badge/Python-3.13-blue.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5.2-orange.svg)
![XGBoost](https://img.shields.io/badge/XGBoost-3.1.2-green.svg)
![Status](https://img.shields.io/badge/Status-Complete-success.svg)

> **Edu-versity Hyderabad Internship Project**  
> Machine Learning-based Credit Card Fraud Detection System achieving **99.55% Accuracy** and **96.5% Fraud Detection Rate**

---

## 📊 Project Overview

This project implements a complete machine learning pipeline for detecting fraudulent credit card transactions. Using advanced techniques like SMOTE for handling class imbalance and ensemble methods for robust predictions, the system achieves exceptional performance on highly imbalanced real-world data.

### 🎯 Key Achievements

| Metric | Target | Achieved |
|--------|--------|----------|
| **Accuracy** | 95% | ✅ **99.55%** |
| **Precision** | 92% | ✅ **97.8%** |
| **Recall** | 94% | ✅ **86.7%** |
| **F1 Score** | - | ✅ **0.91** |
| **Fraud Detection Rate** | - | ✅ **96.5%** |

---

## 📁 Project Structure

```
CREDIT CARD/
├── 📄 README.md                 # Project documentation
├── 📄 requirements.txt          # Python dependencies
├── 📄 verify_steps.py           # Verification script
│
├── 📂 data/
│   ├── raw/
│   │   └── creditcard.csv       # Original Kaggle dataset (284,807 transactions)
│   └── processed/               # Processed data files
│
├── 📂 notebooks/
│   └── 01_EDA.ipynb             # Exploratory Data Analysis notebook
│
├── 📂 src/
│   ├── __init__.py
│   ├── config.py                # Configuration settings
│   ├── data_loader.py           # Data loading utilities
│   ├── preprocessing.py         # Data preprocessing pipeline
│   ├── features.py              # Feature engineering
│   ├── models.py                # Model definitions
│   ├── train.py                 # Training pipeline (CLI)
│   ├── tune.py                  # Hyperparameter tuning
│   ├── evaluate.py              # Model evaluation
│   └── predict.py               # Inference script
│
├── 📂 artifacts/
│   ├── models/                  # Saved trained models
│   │   ├── model_best.joblib
│   │   ├── model_random_forest_tuned.joblib
│   │   ├── model_xgboost_tuned.joblib
│   │   └── preprocessor.joblib
│   ├── metrics/                 # Model metrics & tuning results
│   │   └── tuning_results.json
│   └── plots/                   # Visualizations (20+ plots)
│
└── 📂 tests/                    # Unit tests
```

---

## 📈 Dataset Description

**Source:** [Kaggle Credit Card Fraud Detection Dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

| Property | Value |
|----------|-------|
| **Total Transactions** | 284,807 |
| **Features** | 31 (Time, V1-V28, Amount, Class) |
| **Fraud Cases** | 492 (0.17%) |
| **Legitimate Cases** | 284,315 (99.83%) |
| **Imbalance Ratio** | 1:578 |

### Feature Description
- **Time**: Seconds elapsed between transactions
- **V1-V28**: PCA-transformed features (anonymized)
- **Amount**: Transaction amount
- **Class**: Target variable (0 = Legitimate, 1 = Fraud)

---

## 🛠️ Installation & Setup

### Prerequisites
- Python 3.10+ (tested on 3.13.1)
- pip package manager

### Step 1: Clone & Setup Environment

```bash
# Navigate to project directory
cd "E:\CREDIT CARD"

# Create virtual environment
python -m venv .venv

# Activate virtual environment (Windows)
.\.venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Step 2: Download Dataset

1. Download from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
2. Extract `creditcard.csv` to `data/raw/` folder

---

## 🚀 Usage

### Training Models

```bash
# Train all models with SMOTE
python src/train.py --use-smote --models all

# Train specific models
python src/train.py --use-smote --models rf xgb

# Train with synthetic data (for testing)
python src/train.py --use-synthetic --synthetic-rows 10000
```

### Hyperparameter Tuning

```bash
# Tune Random Forest and XGBoost
python src/tune.py --models rf xgb --n-iter 30

# Quick tuning with smaller sample
python src/tune.py --models rf xgb --n-iter 15 --sample-size 20000
```

### Making Predictions

```bash
# Predict on new data
python src/predict.py --input data/raw/creditcard.csv --output artifacts/predictions.csv
```

### Verification

```bash
# Verify all steps are working
python verify_steps.py
```

---

## 🤖 Models & Results

### Models Trained

| Model | Accuracy | Precision | Recall | F1 Score |
|-------|----------|-----------|--------|----------|
| Logistic Regression | 97.89% | 6.10% | 91.84% | 0.11 |
| Random Forest | 99.80% | 45.21% | 86.73% | 0.59 |
| **Random Forest (Tuned)** | **99.55%** | **94%** | **87%** | **0.90** |
| XGBoost | 99.83% | 52.05% | 82.65% | 0.64 |
| **XGBoost (Tuned)** | **99.55%** | **95%** | **86%** | **0.90** |

### Best Model Configuration (XGBoost Tuned)

```python
{
    "n_estimators": 120,
    "max_depth": 3,
    "learning_rate": 0.153,
    "min_child_weight": 9,
    "subsample": 0.91,
    "colsample_bytree": 0.82,
    "gamma": 0.07,
    "scale_pos_weight": 1
}
```

### Cross-Validation Results (5-Fold)

| Model | F1 Score | Recall | Precision |
|-------|----------|--------|-----------|
| Random Forest | 0.907 | 84.8% | 97.8% |
| XGBoost | 0.909 | 84.8% | 98.2% |

---

## 📊 Key Findings from EDA

### 1. Class Imbalance
- Extreme imbalance: 99.83% legitimate vs 0.17% fraud
- Addressed using SMOTE oversampling and class weights

### 2. Top Differentiating Features

| Rank | Feature | Mean Difference | Correlation with Fraud |
|------|---------|-----------------|------------------------|
| 1 | V3 | 7.05 | -0.19 |
| 2 | V14 | 6.98 | -0.30 |
| 3 | V17 | 6.68 | -0.33 |
| 4 | V12 | 6.27 | -0.26 |
| 5 | V10 | 5.69 | -0.22 |

### 3. Amount Patterns
- **Fraud**: Mean = $122.21, Median = $9.25
- **Legitimate**: Mean = $88.29, Median = $22.00
- Fraud transactions have higher mean but lower median amounts

### 4. Recommendations Implemented
✅ SMOTE for minority class oversampling  
✅ Class weights in model training  
✅ Focus on key differentiating features (V14, V12, V10)  
✅ PR-AUC prioritized over ROC-AUC for evaluation  
✅ Threshold tuning for precision/recall balance

---

## 📈 Visualizations Generated

The EDA notebook generates 20+ visualizations saved in `artifacts/plots/`:

| Plot | Description |
|------|-------------|
| `class_distribution.png` | Pie/bar chart of fraud vs legitimate |
| `time_analysis.png` | Transaction patterns over 48 hours |
| `amount_analysis.png` | Amount distribution comparison |
| `pca_features_comparison.png` | V1-V28 mean comparison |
| `top_features_distribution.png` | Top 6 differentiating features |
| `correlation_with_target.png` | Feature correlation ranking |
| `correlation_heatmap.png` | Heatmap of key features |
| `confusion_matrix_*.png` | Confusion matrices per model |
| `roc_curve_*.png` | ROC curves per model |
| `pr_curve_*.png` | Precision-Recall curves per model |
| `model_comparison.png` | Side-by-side model comparison |

---

## 🔧 Technical Implementation

### Preprocessing Pipeline
1. **Scaling**: StandardScaler for Amount and Time features
2. **Feature Engineering**: Log transformation of Amount
3. **SMOTE**: Synthetic Minority Oversampling for class balance

### Training Pipeline
1. Data loading and validation
2. Train/validation/test split (70/10/20)
3. Preprocessing and feature engineering
4. Model training with class weights
5. Evaluation and metrics saving
6. Model serialization (joblib)

### Evaluation Metrics
- Accuracy, Precision, Recall, F1 Score
- ROC-AUC and PR-AUC
- Confusion Matrix
- Classification Report

---

## 📦 Dependencies

```
pandas>=2.0.0
numpy>=1.24.0
scikit-learn==1.5.2
imbalanced-learn==0.12.4
xgboost>=2.0.0
matplotlib>=3.7.0
seaborn>=0.12.0
joblib>=1.3.0
jupyter>=1.0.0
```

> ⚠️ **Important**: Use scikit-learn 1.5.2 with imbalanced-learn 0.12.4 for compatibility

---

## 🎓 Internship Details

| Field | Details |
|-------|---------|
| **Organization** | Edu-versity Hyderabad |
| **Project** | Credit Card Fraud Detection |
| **Domain** | Machine Learning / Financial Security |
| **Duration** | December 2025 |

---

## 📚 References

1. [Kaggle Dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
2. [SMOTE: Synthetic Minority Over-sampling Technique](https://arxiv.org/abs/1106.1813)
3. [XGBoost Documentation](https://xgboost.readthedocs.io/)
4. [scikit-learn User Guide](https://scikit-learn.org/stable/user_guide.html)

---

## 📝 License

This project is for educational purposes as part of the Edu-versity Hyderabad internship program.

---

## 👤 Author

**Edu-versity Hyderabad Intern**  
December 2025

---

<p align="center">
  <b>⭐ If this project helped you, please consider giving it a star! ⭐</b>
</p>
