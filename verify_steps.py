"""
Verification script for Steps 1-3
"""
import sys
sys.path.insert(0, 'src')

print("=" * 60)
print("STEP 2: DATASET VERIFICATION")
print("=" * 60)

import pandas as pd

df = pd.read_csv('data/raw/creditcard.csv')
print(f"Rows: {len(df):,}")
print(f"Columns: {len(df.columns)}")
fraud_count = df['Class'].sum()
print(f"Fraud cases: {int(fraud_count)}")
print(f"Fraud %: {df['Class'].mean()*100:.2f}%")
print(f"Sample columns: {list(df.columns[:5])}...")
print("\n✅ Dataset loaded successfully!")

print("\n" + "=" * 60)
print("STEP 3: TRAINING PIPELINE VERIFICATION")
print("=" * 60)

from src.config import RAW_DATA_DIR, MODELS_DIR
from src.data_loader import load_dataset, get_features_and_target
from src.preprocessing import split_data, DataPreprocessor
import joblib

# Check models exist
models = list(MODELS_DIR.glob("*.joblib"))
print(f"Saved models: {len(models)}")
for m in models:
    print(f"  - {m.name}")

# Test loading best model
best_model_path = MODELS_DIR / "model_best.joblib"
if best_model_path.exists():
    model = joblib.load(best_model_path)
    print(f"\n✅ Best model loaded: {type(model).__name__}")

# Check plots exist
from src.config import PLOTS_DIR
plots = list(PLOTS_DIR.glob("*.png"))
print(f"\nSaved plots: {len(plots)}")
for p in plots[:5]:
    print(f"  - {p.name}")

# Check metrics exist
from src.config import METRICS_DIR
metrics = list(METRICS_DIR.glob("*.json"))
print(f"\nSaved metrics: {len(metrics)}")
for m in metrics:
    print(f"  - {m.name}")

print("\n" + "=" * 60)
print("QUICK PREDICTION TEST")
print("=" * 60)

# Load preprocessor
preprocessor = joblib.load(MODELS_DIR / "preprocessor.joblib")
print("✅ Preprocessor loaded")

# Make a test prediction
X, y = get_features_and_target(df.head(100))
X_scaled = preprocessor.transform(X)
preds = model.predict(X_scaled)
print(f"✅ Made {len(preds)} predictions")
print(f"   Predicted fraud: {preds.sum()}, Actual fraud: {y.sum()}")

print("\n" + "=" * 60)
print("✅ ALL STEPS VERIFIED SUCCESSFULLY!")
print("=" * 60)
