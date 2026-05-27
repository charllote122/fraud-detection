"""
Fraud Detection API - Simplified Working Version
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import logging
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn
import joblib
import traceback

# Setup logging
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

# Paths
project_root = Path(__file__).resolve().parent.parent
model_path = project_root / "models" / "fraud_detection_production.pkl"

logger.info(f"Looking for model at: {model_path}")
logger.info(f"Model exists: {model_path.exists()}")

# ============================================
# FEATURE ENGINEERING
# ============================================


def engineer_features(df):
    """Add engineered features - EXACT match to training"""
    df = df.copy()

    # Time-based features
    df["Hour"] = (df["Time"] / 3600) % 24
    df["Is_Night"] = ((df["Hour"] < 6) | (df["Hour"] > 22)).astype(int)
    df["Is_Weekend"] = ((df["Hour"] // 24) % 7 >= 5).astype(int)

    # Amount-based features
    df["Log_Amount"] = np.log1p(df["Amount"])
    df["Is_High_Amount"] = (df["Amount"] > 500).astype(int)
    df["Amount_per_Hour"] = df["Amount"] / (df["Time"] + 1)

    # Interaction features
    df["Night_High_Amount"] = (df["Is_Night"] & df["Is_High_Amount"]).astype(int)

    # PCA magnitude (first 10 components)
    v_cols = [f"V{i}" for i in range(1, 11)]
    available = [c for c in v_cols if c in df.columns]
    if available:
        df["PCA_Magnitude"] = np.sqrt(sum(df[c] ** 2 for c in available))
    else:
        df["PCA_Magnitude"] = 0.0

    # V1-V2 interaction
    if "V1" in df.columns and "V2" in df.columns:
        df["V1_V2_Interaction"] = df["V1"] * df["V2"]
    else:
        df["V1_V2_Interaction"] = 0.0

    logger.debug(f"Features after engineering: {df.columns.tolist()}")

    return df


# ============================================
# PYDANTIC MODEL
# ============================================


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


# ============================================
# LOAD MODEL
# ============================================

try:
    model = joblib.load(model_path)
    logger.info("✅ Model loaded successfully")
    MODEL_LOADED = True
except Exception as e:
    logger.error(f"❌ Failed to load model: {e}")
    MODEL_LOADED = False
    model = None

# ============================================
# FASTAPI APP
# ============================================

app = FastAPI(title="Fraud Detection API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def root():
    return {"message": "Fraud Detection API", "model_loaded": MODEL_LOADED}


@app.get("/health")
async def health():
    return {"status": "online", "model_loaded": MODEL_LOADED}


@app.post("/predict")
async def predict(transaction: Transaction):
    if not MODEL_LOADED:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        import time

        start_time = time.time()

        # Log received transaction
        logger.info(
            f"Received transaction: Amount=${transaction.Amount}, Time={transaction.Time}"
        )

        # Convert to DataFrame
        transaction_dict = transaction.model_dump()
        df = pd.DataFrame([transaction_dict])

        # Engineer features
        df = engineer_features(df)

        # Check feature count
        logger.info(f"Features count: {len(df.columns)}")

        # Predict
        prediction = model.predict(df)[0]
        probability = model.predict_proba(df)[0][1]

        # Determine risk level
        if probability < 0.2:
            risk = "Low"
        elif probability < 0.5:
            risk = "Medium"
        elif probability < 0.8:
            risk = "High"
        else:
            risk = "Critical"

        processing_time = (time.time() - start_time) * 1000

        response = {
            "is_fraud": bool(prediction),
            "fraud_probability": float(probability),
            "risk_level": risk,
            "timestamp": datetime.now().isoformat(),
            "model_version": "1.0.0",
            "processing_time_ms": round(processing_time, 2),
        }

        logger.info(f"Prediction: {response}")
        return response

    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


@app.get("/model/info")
async def model_info():
    if not MODEL_LOADED:
        raise HTTPException(status_code=503, detail="Model not loaded")

    return {
        "model_type": "Logistic Regression",
        "model_version": "1.0.0",
        "is_loaded": MODEL_LOADED,
        "engineered_features": [
            "Hour",
            "Is_Night",
            "Log_Amount",
            "Is_High_Amount",
            "Amount_per_Hour",
            "Night_High_Amount",
            "Is_Weekend",
            "PCA_Magnitude",
            "V1_V2_Interaction",
        ],
    }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True, log_level="debug")
