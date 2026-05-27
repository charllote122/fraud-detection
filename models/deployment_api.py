"""
PRODUCTION FRAUD DETECTION API - FIXED COLUMN ORDER
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import pandas as pd
import numpy as np
import logging
import time
from datetime import datetime
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Dynamic path
current_dir = Path(__file__).resolve().parent
model_path = current_dir / "fraud_detection_production.pkl"

print(f"Looking for model at: {model_path}")
print(f"Model exists: {model_path.exists()}")

# Load model
try:
    model = joblib.load(model_path)
    MODEL_LOADED = True
    logger.info("✅ Model loaded successfully")
except Exception as e:
    MODEL_LOADED = False
    logger.error(f"❌ Failed to load model: {e}")

OPTIMAL_THRESHOLD = 0.85


# Request schema
class Transaction(BaseModel):
    Time: float
    Amount: float
    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float


def create_features_in_order(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create features in EXACT same order as training
    Order: Original 30 features first, then 9 engineered
    """
    # Calculate engineered features
    Hour = (df["Time"] / 3600) % 24
    Is_Night = ((Hour < 6) | (Hour > 22)).astype(int)
    Log_Amount = np.log1p(df["Amount"])
    Is_High_Amount = (df["Amount"] > 500).astype(int)
    Amount_per_Hour = df["Amount"] / (df["Time"] + 1)
    Night_High_Amount = (Is_Night & Is_High_Amount).astype(int)
    Is_Weekend = ((Hour // 24) % 7 >= 5).astype(int)

    # PCA Magnitude
    v_cols = [df[f"V{i}"] for i in range(1, 11)]
    PCA_Magnitude = np.sqrt(sum(v**2 for v in v_cols))

    # V1-V2 Interaction
    V1_V2_Interaction = df["V1"] * df["V2"]

    # Create DataFrame with EXACT column order as training
    # First: Original 30 features
    result = pd.DataFrame(
        {
            "Time": df["Time"],
            "V1": df["V1"],
            "V2": df["V2"],
            "V3": df["V3"],
            "V4": df["V4"],
            "V5": df["V5"],
            "V6": df["V6"],
            "V7": df["V7"],
            "V8": df["V8"],
            "V9": df["V9"],
            "V10": df["V10"],
            "V11": df["V11"],
            "V12": df["V12"],
            "V13": df["V13"],
            "V14": df["V14"],
            "V15": df["V15"],
            "V16": df["V16"],
            "V17": df["V17"],
            "V18": df["V18"],
            "V19": df["V19"],
            "V20": df["V20"],
            "V21": df["V21"],
            "V22": df["V22"],
            "V23": df["V23"],
            "V24": df["V24"],
            "V25": df["V25"],
            "V26": df["V26"],
            "V27": df["V27"],
            "V28": df["V28"],
            "Amount": df["Amount"],
            # Then: Engineered features (9)
            "Hour": Hour,
            "Is_Night": Is_Night,
            "Log_Amount": Log_Amount,
            "Is_High_Amount": Is_High_Amount,
            "Amount_per_Hour": Amount_per_Hour,
            "Night_High_Amount": Night_High_Amount,
            "Is_Weekend": Is_Weekend,
            "PCA_Magnitude": PCA_Magnitude,
            "V1_V2_Interaction": V1_V2_Interaction,
        }
    )

    return result


# FastAPI app
app = FastAPI(title="Fraud Detection API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health():
    return {"status": "healthy", "model_loaded": MODEL_LOADED}


@app.get("/model/info")
async def model_info():
    return {
        "model_type": "Logistic Regression",
        "model_version": "1.0.0",
        "features_expected": 39,
        "is_loaded": MODEL_LOADED,
    }


@app.post("/predict")
async def predict(transaction: Transaction):
    if not MODEL_LOADED:
        raise HTTPException(status_code=503, detail="Model not loaded")

    start_time = time.time()

    try:
        # Convert to DataFrame
        input_dict = transaction.dict()
        df = pd.DataFrame([input_dict])

        # Create features in correct order
        df_features = create_features_in_order(df)

        # Log feature count
        logger.info(f"Features shape: {df_features.shape}")
        logger.info(f"Features: {list(df_features.columns)}")

        # Predict
        proba = model.predict_proba(df_features)[0][1]
        is_fraud = proba >= OPTIMAL_THRESHOLD

        # Risk level
        if proba < 0.2:
            risk = "Low"
        elif proba < 0.5:
            risk = "Medium"
        elif proba < 0.8:
            risk = "High"
        else:
            risk = "Critical"

        processing_time = (time.time() - start_time) * 1000

        return {
            "is_fraud": bool(is_fraud),
            "fraud_probability": round(proba, 4),
            "risk_level": risk,
            "threshold_used": OPTIMAL_THRESHOLD,
            "processing_time_ms": round(processing_time, 2),
            "timestamp": datetime.now().isoformat(),
            "model_version": "1.0.0",
        }
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        import traceback

        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
