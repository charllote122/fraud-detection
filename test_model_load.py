"""
Test if model loads correctly
"""

import joblib
from pathlib import Path
import pandas as pd
import numpy as np

model_path = Path("models/fraud_detection_production.pkl")
print(f"Model path: {model_path.absolute()}")
print(f"File size: {model_path.stat().st_size} bytes")

try:
    model = joblib.load(model_path)
    print("✅ Model loaded successfully!")
    print(f"Model type: {type(model)}")
    
    # Check pipeline steps
    if hasattr(model, 'named_steps'):
        print(f"Pipeline steps: {list(model.named_steps.keys())}")
    
    # Test prediction with sample data
    print("\n Testing prediction...")
    
    # Create sample transaction
    sample_data = pd.DataFrame([{
        "Time": 0, "Amount": 100,
        "V1": 0, "V2": 0, "V3": 0, "V4": 0, "V5": 0,
        "V6": 0, "V7": 0, "V8": 0, "V9": 0, "V10": 0,
        "V11": 0, "V12": 0, "V13": 0, "V14": 0, "V15": 0,
        "V16": 0, "V17": 0, "V18": 0, "V19": 0, "V20": 0,
        "V21": 0, "V22": 0, "V23": 0, "V24": 0, "V25": 0,
        "V26": 0, "V27": 0, "V28": 0
    }])
    
    # Add engineered features (same as API)
    sample_data['Hour'] = (sample_data['Time'] / 3600) % 24
    sample_data['Is_Night'] = ((sample_data['Hour'] < 6) | (sample_data['Hour'] > 22)).astype(int)
    sample_data['Is_Weekend'] = ((sample_data['Hour'] // 24) % 7 >= 5).astype(int)
    sample_data['Log_Amount'] = np.log1p(sample_data['Amount'])
    sample_data['Is_High_Amount'] = (sample_data['Amount'] > 500).astype(int)
    sample_data['Amount_per_Hour'] = sample_data['Amount'] / (sample_data['Time'] + 1)
    sample_data['Night_High_Amount'] = (sample_data['Is_Night'] & sample_data['Is_High_Amount']).astype(int)
    
    v_cols = [f'V{i}' for i in range(1, 11)]
    available = [c for c in v_cols if c in sample_data.columns]
    if available:
        sample_data['PCA_Magnitude'] = np.sqrt(sum(sample_data[c]**2 for c in available))
    else:
        sample_data['PCA_Magnitude'] = 0.0
    
    if 'V1' in sample_data.columns and 'V2' in sample_data.columns:
        sample_data['V1_V2_Interaction'] = sample_data['V1'] * sample_data['V2']
    else:
        sample_data['V1_V2_Interaction'] = 0.0
    
    # Predict
    prob = model.predict_proba(sample_data)[0][1]
    pred = model.predict(sample_data)[0]
    
    print(f"Prediction: {pred} (0=Normal, 1=Fraud)")
    print(f"Probability: {prob:.4f}")
    print("✅ Model is working correctly!")
    
except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()
    