"""
Flask REST API for Credit Card Fraud Detection
"""

import sys
import os
from pathlib import Path
from datetime import datetime
from flask import Flask, request, jsonify, render_template, send_from_directory
from flask_cors import CORS
import joblib
import pandas as pd
import numpy as np
import json
import csv

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

# CSV Storage Path
STORAGE_DIR = Path(__file__).parent.parent / 'data' / 'predictions_log'
STORAGE_DIR.mkdir(parents=True, exist_ok=True)
PREDICTIONS_CSV = STORAGE_DIR / 'transaction_history.csv'

# Initialize CSV file with headers if it doesn't exist
def init_csv():
    if not PREDICTIONS_CSV.exists():
        with open(PREDICTIONS_CSV, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                'transaction_id', 'timestamp', 'amount', 'time_feature',
                'prediction', 'is_fraud', 'fraud_probability', 'risk_level',
                'V1', 'V2', 'V3', 'V4', 'V5', 'V6', 'V7', 'V8', 'V9', 'V10',
                'V11', 'V12', 'V13', 'V14', 'V15', 'V16', 'V17', 'V18', 'V19', 'V20',
                'V21', 'V22', 'V23', 'V24', 'V25', 'V26', 'V27', 'V28'
            ])
        print(f"✅ Created transaction log: {PREDICTIONS_CSV}")

def save_transaction(tx_id, data, result):
    """Save transaction to CSV file"""
    try:
        with open(PREDICTIONS_CSV, 'a', newline='') as f:
            writer = csv.writer(f)
            row = [
                tx_id,
                datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                data.get('Amount', 0),
                data.get('Time', 0),
                result['prediction'],
                result['is_fraud'],
                round(result['fraud_probability'], 6),
                result['risk_level']
            ]
            # Add V features
            for i in range(1, 29):
                row.append(data.get(f'V{i}', 0))
            writer.writerow(row)
        return True
    except Exception as e:
        print(f"Error saving transaction: {e}")
        return False

# Initialize CSV on startup
init_csv()

app = Flask(__name__, 
            static_folder='static',
            template_folder='templates')
CORS(app)

# Load model and preprocessor
MODELS_DIR = Path(__file__).parent.parent / 'artifacts' / 'models'
METRICS_DIR = Path(__file__).parent.parent / 'artifacts' / 'metrics'

# Load the tuned XGBoost model
model = joblib.load(MODELS_DIR / 'model_xgboost_tuned.joblib')
preprocessor = joblib.load(MODELS_DIR / 'preprocessor.joblib')

# Get feature order from model
if hasattr(model, 'feature_names_in_'):
    FEATURE_ORDER = list(model.feature_names_in_)
else:
    FEATURE_ORDER = ['Time', 'Amount'] + [f'V{i}' for i in range(1, 29)]

print(f"✅ Model loaded: {type(model).__name__}")
print(f"✅ Features: {len(FEATURE_ORDER)}")


@app.route('/')
def index():
    """Serve the main dashboard"""
    return render_template('index.html')


@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model': type(model).__name__,
        'features': len(FEATURE_ORDER)
    })


@app.route('/api/predict', methods=['POST'])
def predict():
    """
    Predict if a transaction is fraudulent
    
    Expects JSON with transaction features
    """
    try:
        data = request.get_json()
        
        # Generate transaction ID
        tx_id = f"TX{datetime.now().strftime('%Y%m%d%H%M%S%f')[:17]}"
        
        # Create DataFrame with correct feature order
        df = pd.DataFrame([data])
        
        # Ensure all features are present
        for feature in FEATURE_ORDER:
            if feature not in df.columns:
                df[feature] = 0.0
        
        # Reorder columns
        df = df[FEATURE_ORDER]
        
        # Preprocess
        X_scaled = preprocessor.transform(df)
        
        # Predict
        prediction = model.predict(X_scaled)[0]
        probability = model.predict_proba(X_scaled)[0]
        
        result = {
            'success': True,
            'transaction_id': tx_id,
            'prediction': int(prediction),
            'is_fraud': bool(prediction == 1),
            'fraud_probability': float(probability[1]),
            'legitimate_probability': float(probability[0]),
            'confidence': float(max(probability)),
            'risk_level': get_risk_level(probability[1]),
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        
        # Save to CSV
        save_transaction(tx_id, data, result)
        
        return jsonify(result)
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400


@app.route('/api/predict/batch', methods=['POST'])
def predict_batch():
    """
    Predict fraud for multiple transactions
    """
    try:
        data = request.get_json()
        transactions = data.get('transactions', [])
        
        if not transactions:
            return jsonify({'success': False, 'error': 'No transactions provided'}), 400
        
        # Create DataFrame
        df = pd.DataFrame(transactions)
        
        # Ensure all features are present
        for feature in FEATURE_ORDER:
            if feature not in df.columns:
                df[feature] = 0.0
        
        df = df[FEATURE_ORDER]
        
        # Preprocess and predict
        X_scaled = preprocessor.transform(df)
        predictions = model.predict(X_scaled)
        probabilities = model.predict_proba(X_scaled)
        
        results = []
        for i, (pred, prob) in enumerate(zip(predictions, probabilities)):
            results.append({
                'index': i,
                'prediction': int(pred),
                'is_fraud': bool(pred == 1),
                'fraud_probability': float(prob[1]),
                'risk_level': get_risk_level(prob[1])
            })
        
        fraud_count = sum(1 for r in results if r['is_fraud'])
        
        return jsonify({
            'success': True,
            'total': len(results),
            'fraud_count': fraud_count,
            'legitimate_count': len(results) - fraud_count,
            'results': results
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400


@app.route('/api/model/info', methods=['GET'])
def model_info():
    """Get model information"""
    try:
        # Load tuning results if available
        tuning_results = {}
        tuning_file = METRICS_DIR / 'tuning_results.json'
        if tuning_file.exists():
            with open(tuning_file) as f:
                tuning_results = json.load(f)
        
        return jsonify({
            'success': True,
            'model_type': type(model).__name__,
            'features': FEATURE_ORDER,
            'feature_count': len(FEATURE_ORDER),
            'tuning_results': tuning_results.get('xgboost', {})
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400


@app.route('/api/sample', methods=['GET'])
def get_sample():
    """Get sample transaction data for testing"""
    # Sample legitimate transaction
    legitimate = {
        'Time': 82450.0, 'Amount': 15.99,
        'V1': 1.19, 'V2': 0.27, 'V3': 0.17, 'V4': 0.91, 'V5': -0.69,
        'V6': -0.33, 'V7': -0.24, 'V8': 0.04, 'V9': -0.58, 'V10': -0.07,
        'V11': 1.82, 'V12': 0.54, 'V13': -0.26, 'V14': -0.17, 'V15': 0.39,
        'V16': 0.18, 'V17': 0.30, 'V18': -0.24, 'V19': -0.04, 'V20': 0.09,
        'V21': -0.01, 'V22': -0.13, 'V23': -0.03, 'V24': 0.56, 'V25': 0.22,
        'V26': -0.24, 'V27': 0.07, 'V28': 0.02
    }
    
    # Sample fraud transaction
    fraud = {
        'Time': 28692.0, 'Amount': 99.99,
        'V1': -2.31, 'V2': 1.95, 'V3': -1.61, 'V4': 3.99, 'V5': -0.52,
        'V6': -1.43, 'V7': -2.54, 'V8': 1.39, 'V9': -2.77, 'V10': -2.77,
        'V11': 3.20, 'V12': -2.90, 'V13': -0.60, 'V14': -4.29, 'V15': 0.39,
        'V16': -1.14, 'V17': -2.83, 'V18': -0.02, 'V19': 0.42, 'V20': 0.12,
        'V21': 0.66, 'V22': 0.06, 'V23': -0.07, 'V24': -0.18, 'V25': -0.29,
        'V26': 0.29, 'V27': 0.44, 'V28': 0.19
    }
    
    return jsonify({
        'legitimate': legitimate,
        'fraud': fraud
    })


def get_risk_level(probability):
    """Determine risk level based on fraud probability"""
    if probability < 0.2:
        return 'LOW'
    elif probability < 0.5:
        return 'MEDIUM'
    elif probability < 0.8:
        return 'HIGH'
    else:
        return 'CRITICAL'


@app.route('/api/history', methods=['GET'])
def get_history():
    """Get transaction history from CSV"""
    try:
        if not PREDICTIONS_CSV.exists():
            return jsonify({'success': True, 'transactions': [], 'total': 0})
        
        df = pd.read_csv(PREDICTIONS_CSV)
        # Get last 100 transactions, newest first
        df = df.tail(100).iloc[::-1]
        
        transactions = df.to_dict('records')
        
        # Count stats
        total = len(df)
        fraud_count = len(df[df['is_fraud'] == True])
        safe_count = total - fraud_count
        
        return jsonify({
            'success': True,
            'transactions': transactions,
            'total': total,
            'fraud_count': fraud_count,
            'safe_count': safe_count
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400


@app.route('/api/history/download', methods=['GET'])
def download_history():
    """Download transaction history CSV file"""
    try:
        if PREDICTIONS_CSV.exists():
            return send_from_directory(
                STORAGE_DIR,
                'transaction_history.csv',
                as_attachment=True,
                download_name=f'fraud_detection_history_{datetime.now().strftime("%Y%m%d")}.csv'
            )
        else:
            return jsonify({'success': False, 'error': 'No history file found'}), 404
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400


@app.route('/api/history/clear', methods=['POST'])
def clear_history():
    """Clear transaction history"""
    try:
        if PREDICTIONS_CSV.exists():
            os.remove(PREDICTIONS_CSV)
        init_csv()
        return jsonify({'success': True, 'message': 'History cleared'})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400


@app.route('/api/stats', methods=['GET'])
def get_stats():
    """Get overall statistics"""
    try:
        if not PREDICTIONS_CSV.exists():
            return jsonify({
                'success': True,
                'total': 0,
                'fraud_count': 0,
                'safe_count': 0,
                'fraud_rate': 0
            })
        
        df = pd.read_csv(PREDICTIONS_CSV)
        total = len(df)
        fraud_count = len(df[df['is_fraud'] == True])
        safe_count = total - fraud_count
        
        return jsonify({
            'success': True,
            'total': total,
            'fraud_count': fraud_count,
            'safe_count': safe_count,
            'fraud_rate': round(fraud_count / total * 100, 2) if total > 0 else 0
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400


if __name__ == '__main__':
    print("\n" + "="*60)
    print("🔐 Credit Card Fraud Detection API")
    print("="*60)
    print(f"📍 Server: http://localhost:5000")
    print(f"📊 Dashboard: http://localhost:5000")
    print(f"📡 API Health: http://localhost:5000/api/health")
    print("="*60 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)
