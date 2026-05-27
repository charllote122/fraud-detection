"""
================================================================================
COMPLETE FRAUD DETECTION SYSTEM - LOGISTIC REGRESSION ONLY
================================================================================
Every line explained | Production ready | Fast training (15-30 seconds)

Author: ML Engineer
Date: 2024
Purpose: Credit card fraud detection with detailed logging and explanations
================================================================================
"""

# ============================================================================
# SECTION 1: IMPORTS WITH EXPLANATIONS
# ============================================================================

# Standard library imports (Python built-in)
import os
import sys
import json
import time
import logging
import warnings
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional

# Data manipulation (pip install pandas numpy)
import pandas as pd
import numpy as np

# Machine Learning (pip install scikit-learn)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    classification_report,
    average_precision_score,
)

# Imbalance handling (pip install imbalanced-learn)
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE, ADASYN
from imblearn.combine import SMOTETomek

# Model persistence
import joblib

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore")

# ============================================================================
# SECTION 2: LOGGING CONFIGURATION
# ============================================================================

# Configure logging to see progress in real-time
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ============================================================================
# SECTION 3: PATH CONFIGURATION
# ============================================================================

# Get the directory where this script is located
script_dir = Path(__file__).resolve().parent

# Project root is one level up (where data/, models/, etc. are)
project_root = script_dir.parent

# Path to the credit card dataset
data_path = project_root / "data" / "raw" / "creditcard.csv"

# Directory to save trained models
models_dir = project_root / "models"
models_dir.mkdir(parents=True, exist_ok=True)

# Directory to save reports and visualizations
reports_dir = project_root / "reports"
reports_dir.mkdir(parents=True, exist_ok=True)

# Directory for logs
logs_dir = project_root / "logs"
logs_dir.mkdir(parents=True, exist_ok=True)

logger.info("=" * 80)
logger.info(" " * 25 + "FRAUD DETECTION SYSTEM")
logger.info(" " * 20 + "Logistic Regression Only")
logger.info("=" * 80)
logger.info(f"Project Root: {project_root}")
logger.info(f"Data Path: {data_path}")
logger.info(f"Models Directory: {models_dir}")
logger.info(f"Reports Directory: {reports_dir}")

# ============================================================================
# SECTION 4: DATA VALIDATION
# ============================================================================


def validate_data(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Validate dataset and return statistics

    Args:
        df: Input dataframe

    Returns:
        Dictionary with validation statistics
    """
    logger.info("\n" + "=" * 80)
    logger.info("STEP 1: DATA VALIDATION")
    logger.info("=" * 80)

    stats = {
        "rows": len(df),
        "columns": len(df.columns),
        "missing_values": df.isnull().sum().sum(),
        "duplicates": df.duplicated().sum(),
        "memory_usage_mb": df.memory_usage(deep=True).sum() / 1024 / 1024,
    }

    logger.info(f"✅ Rows: {stats['rows']:,}")
    logger.info(f"✅ Columns: {stats['columns']}")
    logger.info(f"✅ Missing values: {stats['missing_values']}")
    logger.info(f"✅ Duplicates: {stats['duplicates']:,}")
    logger.info(f"✅ Memory usage: {stats['memory_usage_mb']:.2f} MB")

    # Check for class imbalance (critical for fraud detection)
    if "Class" in df.columns:
        fraud_count = (df["Class"] == 1).sum()
        normal_count = (df["Class"] == 0).sum()
        stats["fraud_count"] = fraud_count
        stats["normal_count"] = normal_count
        stats["fraud_percentage"] = (fraud_count / len(df)) * 100

        logger.info(f"\n⚠️ CLASS DISTRIBUTION:")
        logger.info(
            f"  Normal transactions: {normal_count:,} ({normal_count/len(df)*100:.2f}%)"
        )
        logger.info(
            f"  Fraud transactions: {fraud_count:,} ({fraud_count/len(df)*100:.4f}%)"
        )
        logger.info(f"  Imbalance ratio: {normal_count/fraud_count:.1f}:1")

    return stats


# ============================================================================
# SECTION 5: OUTLIER HANDLING
# ============================================================================


def handle_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """
    Handle outliers using winsorization (capping at percentiles)

    Args:
        df: Input dataframe

    Returns:
        Dataframe with capped outliers
    """
    logger.info("\n" + "=" * 80)
    logger.info("STEP 2: OUTLIER HANDLING")
    logger.info("=" * 80)

    df = df.copy()

    # Handle Amount outliers (transactions with extreme values)
    original_max = df["Amount"].max()
    cap_99 = df["Amount"].quantile(0.99)
    df["Amount"] = df["Amount"].clip(0, cap_99)

    logger.info(f"📉 Amount outlier capping:")
    logger.info(f"   Original max: ${original_max:,.2f}")
    logger.info(f"   99th percentile: ${cap_99:,.2f}")
    logger.info(f"   Capped {len(df[df['Amount'] > cap_99]):,} transactions")

    # Handle V features (PCA components) - cap at 99th percentile
    v_features = [col for col in df.columns if col.startswith("V")]
    capped_count = 0

    for col in v_features:
        cap_val = df[col].quantile(0.99)
        original_outliers = len(df[df[col].abs() > cap_val])
        df[col] = df[col].clip(-cap_val, cap_val)
        capped_count += original_outliers

    logger.info(f"📉 V-features outlier capping:")
    logger.info(f"   Features processed: {len(v_features)}")
    logger.info(f"   Total outliers capped: {capped_count:,}")

    return df


# ============================================================================
# SECTION 6: FEATURE ENGINEERING
# ============================================================================


def engineer_features(X: pd.DataFrame) -> pd.DataFrame:
    """
    Create new features to improve fraud detection

    Why these features?
    - Hour: Frauds often happen at specific times (night)
    - Log_Amount: Normalize skewed amount distribution
    - Amount_per_Hour: Transaction frequency patterns
    - Night_Amount: High amounts at night are suspicious
    - Weekend_Transaction: Different patterns on weekends
    """
    logger.info("\n" + "=" * 80)
    logger.info("STEP 3: FEATURE ENGINEERING")
    logger.info("=" * 80)

    X = X.copy()
    original_features = X.shape[1]

    # Feature 1: Hour of day (0-23)
    # Frauds often occur during night hours when cardholders are asleep
    X["Hour"] = (X["Time"] / 3600) % 24
    logger.info(f"✅ Added 'Hour' - captures time-of-day patterns")

    # Feature 2: Is it night? (22:00 - 06:00)
    # Fraudulent transactions are more common at night
    X["Is_Night"] = ((X["Hour"] < 6) | (X["Hour"] > 22)).astype(int)
    logger.info(f"✅ Added 'Is_Night' - binary indicator for night time")

    # Feature 3: Log of amount (handles skewed distribution)
    # Makes amount feature more Gaussian for logistic regression
    X["Log_Amount"] = np.log1p(X["Amount"])
    logger.info(f"✅ Added 'Log_Amount' - normalized transaction amount")

    # Feature 4: Is amount high? (> $500)
    # High-value transactions are riskier
    X["Is_High_Amount"] = (X["Amount"] > 500).astype(int)
    logger.info(f"✅ Added 'Is_High_Amount' - flags transactions > $500")

    # Feature 5: Amount per hour (velocity)
    # Multiple high-value transactions in short time = suspicious
    X["Amount_per_Hour"] = X["Amount"] / (X["Time"] + 1)
    logger.info(f"✅ Added 'Amount_per_Hour' - transaction velocity")

    # Feature 6: Night high amount
    # Combination of night time + high amount = very suspicious
    X["Night_High_Amount"] = (X["Is_Night"] & X["Is_High_Amount"]).astype(int)
    logger.info(f"✅ Added 'Night_High_Amount' - night + high amount interaction")

    # Feature 7: Weekend indicator (Saturday/Sunday)
    # Different spending patterns on weekends
    X["Is_Weekend"] = ((X["Hour"] // 24) % 7 >= 5).astype(int)
    logger.info(f"✅ Added 'Is_Weekend' - weekend transaction flag")

    # Feature 8: PCA magnitude (norm of first 10 components)
    # Fraud often has extreme values across many PCA components
    v_cols = [col for col in X.columns if col.startswith("V")][:10]
    if len(v_cols) >= 5:
        X["PCA_Magnitude"] = np.sqrt(sum(X[col] ** 2 for col in v_cols[:10]))
        logger.info(
            f"✅ Added 'PCA_Magnitude' - Euclidean norm of top 10 PCA components"
        )

    # Feature 9: V1-V2 interaction (important interaction)
    # Top PCA components often have interactions
    if "V1" in X.columns and "V2" in X.columns:
        X["V1_V2_Interaction"] = X["V1"] * X["V2"]
        logger.info(f"✅ Added 'V1_V2_Interaction' - product of top 2 PCA components")

    new_features = X.shape[1] - original_features
    logger.info(f"\n📊 Feature engineering complete:")
    logger.info(f"   Original features: {original_features}")
    logger.info(f"   New features added: {new_features}")
    logger.info(f"   Total features: {X.shape[1]}")

    return X


# ============================================================================
# SECTION 7: DATA SPLITTING
# ============================================================================


def split_data(X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
    """
    Split data into train, validation, and test sets

    Ratios:
    - Train: 70% (for training the model)
    - Validation: 15% (for tuning hyperparameters)
    - Test: 15% (for final evaluation)

    Stratify ensures same fraud ratio in all splits
    """
    logger.info("\n" + "=" * 80)
    logger.info("STEP 4: DATA SPLITTING")
    logger.info("=" * 80)

    # First split: Separate test set (30% of total)
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X,
        y,
        test_size=0.30,  # 30% for test
        stratify=y,  # Maintain class distribution
        random_state=42,  # Reproducibility
    )

    # Second split: Separate validation from train (15% of total = 50% of remaining)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=0.15 / 0.70,  # 15% of total = 50% of remaining
        stratify=y_train_val,
        random_state=42,
    )

    splits = {
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
    }

    logger.info(f"📊 Split sizes:")
    logger.info(
        f"   Training:   {len(X_train):>8,} samples ({y_train.mean():.4%} fraud)"
    )
    logger.info(f"   Validation: {len(X_val):>8,} samples ({y_val.mean():.4%} fraud)")
    logger.info(f"   Test:       {len(X_test):>8,} samples ({y_test.mean():.4%} fraud)")

    return splits


# ============================================================================
# SECTION 8: PIPELINE BUILDING
# ============================================================================


def build_pipeline() -> ImbPipeline:
    """
    Build the complete logistic regression pipeline

    Pipeline steps:
    1. Scale features (StandardScaler - standardize to mean=0, std=1)
    2. Handle imbalance (SMOTE - create synthetic fraud samples)
    3. Logistic Regression classifier

    Why StandardScaler? Logistic regression assumes features are on similar scales
    Why SMOTE? Fraud is rare (0.17%), SMOTE creates synthetic fraud examples
    """
    logger.info("\n" + "=" * 80)
    logger.info("STEP 5: BUILDING PIPELINE")
    logger.info("=" * 80)

    # Step 1: Feature scaling
    # StandardScaler: (x - mean) / std -> features have mean=0, variance=1
    scaler = StandardScaler()
    logger.info("✅ Scaler: StandardScaler (standardizes features)")

    # Step 2: Handle class imbalance with SMOTE
    # SMOTE: Synthetic Minority Over-sampling Technique
    # Creates synthetic fraud examples by interpolating between existing ones
    # sampling_strategy=0.3 means after SMOTE, fraud will be 30% of normal
    smote = SMOTE(
        random_state=42,
        sampling_strategy=0.3,  # Fraud becomes 30% of normal count
        k_neighbors=5,  # Use 5 nearest neighbors for interpolation
    )
    logger.info("✅ Sampler: SMOTE (creates synthetic fraud examples)")

    # Step 3: Logistic Regression classifier
    # C=0.1: Strong regularization (prevents overfitting)
    # penalty='l2': L2 regularization (Ridge)
    # class_weight='balanced': Automatically adjust weights for imbalance
    # solver='liblinear': Fast solver for smaller datasets
    # max_iter=1000: Enough iterations for convergence
    lr = LogisticRegression(
        C=0.1,  # Regularization strength (lower = stronger)
        penalty="l2",  # L2 regularization (Ridge)
        solver="liblinear",  # Optimization algorithm
        class_weight="balanced",  # Handle imbalance
        random_state=42,  # Reproducibility
        max_iter=1000,  # Maximum iterations
        tol=1e-4,  # Tolerance for stopping criteria
    )
    logger.info("✅ Classifier: Logistic Regression")
    logger.info("   - C=0.1 (regularization strength)")
    logger.info("   - penalty='l2' (Ridge regularization)")
    logger.info("   - class_weight='balanced' (handles imbalance)")

    # Combine all steps into a single pipeline
    pipeline = ImbPipeline([("scaler", scaler), ("sampler", smote), ("classifier", lr)])

    logger.info("\n📦 Pipeline created successfully!")

    return pipeline


# ============================================================================
# SECTION 9: MODEL TRAINING
# ============================================================================


def train_model(
    pipeline: ImbPipeline, X_train: pd.DataFrame, y_train: pd.Series
) -> ImbPipeline:
    """
    Train the logistic regression model

    Training process:
    1. Scale features using mean/std from training data
    2. Apply SMOTE to create synthetic fraud samples
    3. Train logistic regression on balanced data
    """
    logger.info("\n" + "=" * 80)
    logger.info("STEP 6: MODEL TRAINING")
    logger.info("=" * 80)

    logger.info(f"🏋️ Training on {len(X_train):,} samples...")
    start_time = time.time()

    pipeline.fit(X_train, y_train)

    training_time = time.time() - start_time
    logger.info(f"✅ Training complete in {training_time:.2f} seconds")

    return pipeline


# ============================================================================
# SECTION 10: MODEL EVALUATION
# ============================================================================


def evaluate_model(
    pipeline: ImbPipeline, X: pd.DataFrame, y: pd.Series, dataset_name: str
) -> Dict[str, float]:
    """
    Evaluate model performance with multiple metrics

    Metrics explained:
    - Accuracy: Overall correctness (not good for imbalanced data)
    - Precision: When we say FRAUD, how often are we right?
    - Recall: How much fraud did we catch?
    - F1: Harmonic mean of precision and recall
    - ROC-AUC: Model's ability to separate classes
    - Average Precision: Better for imbalanced data than ROC-AUC
    """
    logger.info(f"\n📊 Evaluating on {dataset_name} set...")

    # Get predictions
    y_pred = pipeline.predict(X)  # Binary predictions (0 or 1)
    y_proba = pipeline.predict_proba(X)[:, 1]  # Probability of fraud (0-1)

    # Calculate metrics
    metrics = {
        "accuracy": accuracy_score(y, y_pred),
        "precision": precision_score(y, y_pred),
        "recall": recall_score(y, y_pred),
        "f1_score": f1_score(y, y_pred),
        "roc_auc": roc_auc_score(y, y_proba),
        "avg_precision": average_precision_score(y, y_proba),
    }

    # Log results
    logger.info(
        f"   Accuracy:       {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)"
    )
    logger.info(
        f"   Precision:      {metrics['precision']:.4f} ({metrics['precision']*100:.2f}%)"
    )
    logger.info(
        f"   Recall:         {metrics['recall']:.4f} ({metrics['recall']*100:.2f}%)"
    )
    logger.info(f"   F1-Score:       {metrics['f1_score']:.4f}")
    logger.info(f"   ROC-AUC:        {metrics['roc_auc']:.4f}")
    logger.info(f"   Avg Precision:  {metrics['avg_precision']:.4f}")

    return metrics


# ============================================================================
# SECTION 11: CONFUSION MATRIX ANALYSIS
# ============================================================================


def analyze_confusion_matrix(pipeline: ImbPipeline, X: pd.DataFrame, y: pd.Series):
    """
    Analyze confusion matrix for business insights

    Terms:
    - True Negatives (TN): Correctly identified normal transactions
    - False Positives (FP): Normal flagged as fraud (false alarms)
    - False Negatives (FN): Missed fraud (most dangerous!)
    - True Positives (TP): Correctly identified fraud
    """
    logger.info("\n" + "=" * 80)
    logger.info("STEP 7: CONFUSION MATRIX ANALYSIS")
    logger.info("=" * 80)

    y_pred = pipeline.predict(X)
    cm = confusion_matrix(y, y_pred)
    tn, fp, fn, tp = cm.ravel()

    logger.info(f"\n📊 Confusion Matrix:")
    logger.info(f"   {'':15} | Predicted Normal | Predicted Fraud")
    logger.info(f"   {'Actual Normal':15} | {tn:>15,} | {fp:>15,}")
    logger.info(f"   {'Actual Fraud':15} | {fn:>15,} | {tp:>15,}")

    logger.info(f"\n📈 Business Metrics:")
    logger.info(
        f"   False Alarm Rate:  {fp/(tn+fp)*100:.2f}% (Normal flagged as fraud)"
    )
    logger.info(f"   Fraud Detection:   {tp/(tp+fn)*100:.2f}% (Fraud caught)")
    logger.info(
        f"   Missed Fraud:      {fn/(tp+fn)*100:.2f}% (Fraud missed - CRITICAL!)"
    )

    # Calculate cost if applicable (example with assumed costs)
    cost_fp = 25  # Cost of investigating false alarm ($25)
    cost_fn = 500  # Cost of missed fraud ($500 chargeback)

    estimated_cost = (fp * cost_fp) + (fn * cost_fn)
    logger.info(f"\n💰 Estimated Cost (example):")
    logger.info(f"   False alarm cost: {fp:,} × ${cost_fp} = ${fp * cost_fp:,.2f}")
    logger.info(f"   Missed fraud cost: {fn:,} × ${cost_fn} = ${fn * cost_fn:,.2f}")
    logger.info(f"   Total estimated cost: ${estimated_cost:,.2f}")

    return {"tn": tn, "fp": fp, "fn": fn, "tp": tp}


# ============================================================================
# SECTION 12: FEATURE IMPORTANCE (COEFFICIENTS)
# ============================================================================


def analyze_feature_importance(pipeline: ImbPipeline, feature_names: List[str]):
    """
    Analyze logistic regression coefficients to understand feature importance

    Positive coefficient: Increases fraud probability
    Negative coefficient: Decreases fraud probability
    Larger absolute value = More important
    """
    logger.info("\n" + "=" * 80)
    logger.info("STEP 8: FEATURE IMPORTANCE ANALYSIS")
    logger.info("=" * 80)

    # Extract the logistic regression model from pipeline
    lr_model = pipeline.named_steps["classifier"]
    coefficients = lr_model.coef_[0]

    # Create dataframe with feature importance
    importance_df = pd.DataFrame(
        {
            "feature": feature_names,
            "coefficient": coefficients,
            "abs_coefficient": np.abs(coefficients),
        }
    ).sort_values("abs_coefficient", ascending=False)

    logger.info(f"\n🔍 Top 15 Most Important Features:")
    logger.info(f"   {'Rank':<4} {'Feature':<25} {'Coefficient':<12} {'Impact'}")
    logger.info(f"   {'-'*50}")

    for i, row in importance_df.head(15).iterrows():
        impact = (
            "🔴 INCREASES fraud" if row["coefficient"] > 0 else "🟢 DECREASES fraud"
        )
        logger.info(
            f"   {i+1:<4} {row['feature']:<25} {row['coefficient']:+8.4f}  {impact}"
        )

    # Save to CSV for later analysis
    importance_path = reports_dir / "feature_importance.csv"
    importance_df.to_csv(importance_path, index=False)
    logger.info(f"\n💾 Feature importance saved to: {importance_path}")

    return importance_df


# ============================================================================
# SECTION 13: PROBABILITY THRESHOLD OPTIMIZATION
# ============================================================================


def find_optimal_threshold(
    pipeline: ImbPipeline, X_val: pd.DataFrame, y_val: pd.Series
):
    """
    Find optimal probability threshold to balance precision and recall

    Default threshold is 0.5, but we can adjust:
    - Lower threshold: Catch more fraud (higher recall) but more false alarms
    - Higher threshold: Fewer false alarms (higher precision) but miss more fraud
    """
    logger.info("\n" + "=" * 80)
    logger.info("STEP 9: THRESHOLD OPTIMIZATION")
    logger.info("=" * 80)

    # Get validation probabilities
    y_proba = pipeline.predict_proba(X_val)[:, 1]

    # Try different thresholds
    thresholds = np.arange(0.1, 0.9, 0.05)
    results = []

    for threshold in thresholds:
        y_pred = (y_proba >= threshold).astype(int)
        precision = precision_score(y_val, y_pred, zero_division=0)
        recall = recall_score(y_val, y_pred, zero_division=0)
        f1 = f1_score(y_val, y_pred, zero_division=0)

        results.append(
            {"threshold": threshold, "precision": precision, "recall": recall, "f1": f1}
        )

    results_df = pd.DataFrame(results)

    # Find threshold that maximizes F1 score
    best_idx = results_df["f1"].idxmax()
    best_threshold = results_df.iloc[best_idx]["threshold"]
    best_f1 = results_df.iloc[best_idx]["f1"]

    logger.info(f"\n🎯 Optimal threshold: {best_threshold:.2f} (F1 = {best_f1:.4f})")
    logger.info(
        f"\n   {'Threshold':<10} {'Precision':<12} {'Recall':<12} {'F1-Score':<12}"
    )
    logger.info(f"   {'-'*45}")

    for _, row in results_df.iterrows():
        marker = " ← OPTIMAL" if row["threshold"] == best_threshold else ""
        logger.info(
            f"   {row['threshold']:<10.2f} {row['precision']:<12.4f} {row['recall']:<12.4f} {row['f1']:<12.4f}{marker}"
        )

    return best_threshold


# ============================================================================
# SECTION 14: MODEL SAVING
# ============================================================================


def save_model(
    pipeline: ImbPipeline,
    metrics: Dict[str, float],
    feature_names: List[str],
    threshold: float,
):
    """
    Save model and all associated metadata for production use
    """
    logger.info("\n" + "=" * 80)
    logger.info("STEP 10: SAVING MODEL FOR PRODUCTION")
    logger.info("=" * 80)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Save the model
    model_filename = f"fraud_detection_lr_{timestamp}.pkl"
    model_path = models_dir / model_filename
    joblib.dump(pipeline, model_path)
    logger.info(f"💾 Model saved: {model_path}")

    # Save production model (always use this path for API)
    prod_model_path = models_dir / "fraud_detection_production.pkl"
    joblib.dump(pipeline, prod_model_path)
    logger.info(f"💾 Production model saved: {prod_model_path}")

    # Save metadata
    metadata = {
        "model_name": "Logistic Regression",
        "timestamp": timestamp,
        "training_date": datetime.now().isoformat(),
        "features": feature_names,
        "n_features": len(feature_names),
        "optimal_threshold": threshold,
        "performance": metrics,
        "model_path": str(model_path),
    }

    metadata_path = models_dir / f"model_metadata_{timestamp}.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)
    logger.info(f"💾 Metadata saved: {metadata_path}")

    return prod_model_path


# ============================================================================
# SECTION 15: PRODUCTION DEPLOYMENT CODE GENERATION
# ============================================================================


def generate_deployment_code(model_path: Path, threshold: float = 0.5):
    """
    Generate ready-to-use FastAPI deployment code
    """
    logger.info("\n" + "=" * 80)
    logger.info("STEP 11: GENERATING DEPLOYMENT CODE")
    logger.info("=" * 80)

    deployment_code = f'''
"""
PRODUCTION FRAUD DETECTION API
Auto-generated from training script
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import joblib
import pandas as pd
import numpy as np
from typing import List, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load model
model = joblib.load('{model_path}')
OPTIMAL_THRESHOLD = {threshold}

# Define request schema
class Transaction(BaseModel):
    """Single transaction for fraud detection"""
    Time: float = Field(..., description="Seconds from first transaction")
    Amount: float = Field(..., description="Transaction amount in USD")
    V1: float = Field(..., description="PCA component 1")
    V2: float = Field(..., description="PCA component 2")
    V3: float = Field(..., description="PCA component 3")
    V4: float = Field(..., description="PCA component 4")
    V5: float = Field(..., description="PCA component 5")
    V6: float = Field(..., description="PCA component 6")
    V7: float = Field(..., description="PCA component 7")
    V8: float = Field(..., description="PCA component 8")
    V9: float = Field(..., description="PCA component 9")
    V10: float = Field(..., description="PCA component 10")
    V11: float = Field(..., description="PCA component 11")
    V12: float = Field(..., description="PCA component 12")
    V13: float = Field(..., description="PCA component 13")
    V14: float = Field(..., description="PCA component 14")
    V15: float = Field(..., description="PCA component 15")
    V16: float = Field(..., description="PCA component 16")
    V17: float = Field(..., description="PCA component 17")
    V18: float = Field(..., description="PCA component 18")
    V19: float = Field(..., description="PCA component 19")
    V20: float = Field(..., description="PCA component 20")
    V21: float = Field(..., description="PCA component 21")
    V22: float = Field(..., description="PCA component 22")
    V23: float = Field(..., description="PCA component 23")
    V24: float = Field(..., description="PCA component 24")
    V25: float = Field(..., description="PCA component 25")
    V26: float = Field(..., description="PCA component 26")
    V27: float = Field(..., description="PCA component 27")
    V28: float = Field(..., description="PCA component 28")

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add engineered features (must match training)"""
    df = df.copy()
    df['Hour'] = (df['Time'] / 3600) % 24
    df['Is_Night'] = ((df['Hour'] < 6) | (df['Hour'] > 22)).astype(int)
    df['Log_Amount'] = np.log1p(df['Amount'])
    df['Is_High_Amount'] = (df['Amount'] > 500).astype(int)
    df['Amount_per_Hour'] = df['Amount'] / (df['Time'] + 1)
    df['Night_High_Amount'] = (df['Is_Night'] & df['Is_High_Amount']).astype(int)
    return df

app = FastAPI(title="Fraud Detection API", version="1.0.0")

@app.get("/health")
async def health():
    return {{"status": "healthy", "model_loaded": True}}

@app.post("/predict")
async def predict(transaction: Transaction):
    """Predict if transaction is fraudulent"""
    try:
        # Convert to DataFrame
        df = pd.DataFrame([transaction.dict()])
        
        # Add features
        df = add_features(df)
        
        # Get fraud probability
        proba = model.predict_proba(df)[0][1]
        
        # Apply threshold
        is_fraud = proba >= OPTIMAL_THRESHOLD
        
        # Determine risk level
        if proba < 0.2:
            risk = "Low"
        elif proba < 0.5:
            risk = "Medium"
        elif proba < 0.8:
            risk = "High"
        else:
            risk = "Critical"
        
        return {{
            "is_fraud": bool(is_fraud),
            "fraud_probability": round(proba, 4),
            "risk_level": risk,
            "threshold_used": OPTIMAL_THRESHOLD
        }}
    except Exception as e:
        logger.error(f"Prediction error: {{e}}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
'''

    # Save deployment code
    deploy_path = models_dir / "deployment_api.py"
    with open(deploy_path, "w") as f:
        f.write(deployment_code)

    logger.info(f"💾 Deployment API code saved: {deploy_path}")
    logger.info(f"   To run: python {deploy_path}")

    return deploy_path


# ============================================================================
# SECTION 16: MAIN EXECUTION
# ============================================================================


def main():
    """Main execution function - runs complete pipeline"""

    # Record start time
    total_start = time.time()

    try:
        # 1. Load data
        logger.info("\n📥 Loading dataset...")
        df = pd.read_csv(data_path)

        # 2. Validate data
        stats = validate_data(df)

        # 3. Handle outliers
        df = handle_outliers(df)

        # 4. Separate features and target
        X = df.drop("Class", axis=1)
        y = df["Class"]
        original_features = X.columns.tolist()

        # 5. Feature engineering
        X = engineer_features(X)

        # 6. Split data
        splits = split_data(X, y)
        X_train, X_val, X_test = splits["X_train"], splits["X_val"], splits["X_test"]
        y_train, y_val, y_test = splits["y_train"], splits["y_val"], splits["y_test"]

        # 7. Build pipeline
        pipeline = build_pipeline()

        # 8. Train model
        pipeline = train_model(pipeline, X_train, y_train)

        # 9. Evaluate on all sets
        logger.info("\n" + "=" * 80)
        logger.info("MODEL PERFORMANCE SUMMARY")
        logger.info("=" * 80)

        train_metrics = evaluate_model(pipeline, X_train, y_train, "Training")
        val_metrics = evaluate_model(pipeline, X_val, y_val, "Validation")
        test_metrics = evaluate_model(pipeline, X_test, y_test, "Test")

        # 10. Confusion matrix analysis
        cm_results = analyze_confusion_matrix(pipeline, X_test, y_test)

        # 11. Feature importance
        # Get all feature names after engineering
        feature_names = X_train.columns.tolist()
        importance_df = analyze_feature_importance(pipeline, feature_names)

        # 12. Find optimal threshold
        optimal_threshold = find_optimal_threshold(pipeline, X_val, y_val)

        # 13. Save model
        model_path = save_model(
            pipeline, test_metrics, feature_names, optimal_threshold
        )

        # 14. Generate deployment code
        deploy_path = generate_deployment_code(model_path, optimal_threshold)

        # 15. Final summary
        total_time = time.time() - total_start

        logger.info("\n" + "=" * 80)
        logger.info("✅ TRAINING PIPELINE COMPLETE!")
        logger.info("=" * 80)
        logger.info(f"\n📊 Final Performance (Test Set):")
        logger.info(f"   ROC-AUC:   {test_metrics['roc_auc']:.4f}")
        logger.info(f"   Precision: {test_metrics['precision']:.4f}")
        logger.info(f"   Recall:    {test_metrics['recall']:.4f}")
        logger.info(f"   F1-Score:  {test_metrics['f1_score']:.4f}")

        logger.info(f"\n🎯 Fraud Detection Capability:")
        logger.info(f"   Catch {test_metrics['recall']*100:.1f}% of all fraud cases")
        logger.info(f"   {cm_results['tp']:,} frauds correctly identified")
        logger.info(f"   {cm_results['fn']:,} frauds missed")

        logger.info(
            f"\n⏱️  Total execution time: {total_time/60:.1f} minutes ({total_time:.1f} seconds)"
        )

        logger.info(f"\n💾 Artifacts saved:")
        logger.info(f"   Model: {model_path}")
        logger.info(f"   Deployment API: {deploy_path}")
        logger.info(f"   Feature importance: {reports_dir / 'feature_importance.csv'}")

        logger.info(f"\n🚀 Next steps:")
        logger.info(f"   1. Start API: python {deploy_path}")
        logger.info(f"   2. Run dashboard: streamlit run src/streamlit_app.py")
        logger.info(f"   3. Test: curl http://localhost:8000/health")

    except Exception as e:
        logger.error(f"❌ Pipeline failed: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)


# ============================================================================
# SECTION 17: SCRIPT ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    main()
