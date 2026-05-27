"""
Utility functions for fraud detection system
Includes helpers for data processing, logging, metrics, and visualization
"""

import os
import sys
import json
import logging
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Optional, Any, Union
import hashlib
import time
from functools import wraps

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
    classification_report,
    roc_auc_score,
)


# Setup logging
def setup_logger(
    name: str, log_file: Optional[Path] = None, level=logging.INFO
) -> logging.Logger:
    """
    Setup logger with file and console handlers

    Args:
        name: Logger name
        log_file: Path to log file (optional)
        level: Logging level

    Returns:
        Configured logger
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)

    # Create formatter
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # File handler
    if log_file:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


# Timing decorator
def timer(func):
    """Decorator to measure function execution time"""

    @wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        elapsed = (end_time - start_time) * 1000  # Convert to ms
        logger = logging.getLogger(__name__)
        logger.debug(f"{func.__name__} took {elapsed:.2f}ms")
        return result

    return wrapper


# Memory usage decorator
def memory_tracker(func):
    """Decorator to track memory usage (rough estimate)"""

    @wraps(func)
    def wrapper(*args, **kwargs):
        import psutil

        process = psutil.Process()
        mem_before = process.memory_info().rss / 1024 / 1024  # MB

        result = func(*args, **kwargs)

        mem_after = process.memory_info().rss / 1024 / 1024  # MB
        logger = logging.getLogger(__name__)
        logger.debug(f"{func.__name__} memory usage: {mem_after - mem_before:.2f} MB")

        return result

    return wrapper


# Data validation functions
def validate_dataframe(
    df: pd.DataFrame, required_columns: List[str]
) -> Tuple[bool, List[str]]:
    """
    Validate dataframe has required columns

    Args:
        df: Input dataframe
        required_columns: List of required column names

    Returns:
        (is_valid, missing_columns)
    """
    missing_columns = [col for col in required_columns if col not in df.columns]
    is_valid = len(missing_columns) == 0
    return is_valid, missing_columns


def validate_transaction(transaction: Dict[str, float]) -> Tuple[bool, List[str]]:
    """
    Validate transaction data

    Args:
        transaction: Transaction dictionary

    Returns:
        (is_valid, error_messages)
    """
    errors = []

    # Check required fields
    required_fields = ["Time", "Amount"] + [f"V{i}" for i in range(1, 29)]
    for field in required_fields:
        if field not in transaction:
            errors.append(f"Missing field: {field}")

    # Validate Amount
    if "Amount" in transaction:
        amount = transaction["Amount"]
        if amount <= 0:
            errors.append(f"Amount must be positive, got {amount}")
        if amount > 50000:
            errors.append(f"Amount too high (>50000), got {amount}")

    # Validate Time
    if "Time" in transaction:
        time_val = transaction["Time"]
        if time_val < 0:
            errors.append(f"Time cannot be negative, got {time_val}")
        if time_val > 172800:  # 48 hours
            errors.append(f"Time exceeds 48 hours, got {time_val}")

    return len(errors) == 0, errors


# Feature engineering helpers
def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add time-based features"""
    df = df.copy()
    df["Hour"] = (df["Time"] / 3600) % 24
    df["Is_Night"] = ((df["Hour"] < 6) | (df["Hour"] > 22)).astype(int)
    df["Is_Early_Morning"] = ((df["Hour"] >= 4) & (df["Hour"] <= 8)).astype(int)
    df["Is_Late_Night"] = ((df["Hour"] >= 0) & (df["Hour"] <= 5)).astype(int)
    return df


def add_amount_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add amount-based features"""
    df = df.copy()
    df["Log_Amount"] = np.log1p(df["Amount"])
    df["Amount_Sqrt"] = np.sqrt(df["Amount"] + 1)
    df["Amount_Scaled"] = df["Amount"] / (df["Amount"].max() + 1e-6)
    return df


def add_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add interaction features between PCA components"""
    df = df.copy()
    if "V1" in df.columns and "V2" in df.columns:
        df["V1_V2_Interaction"] = df["V1"] * df["V2"]
    if "V1" in df.columns and "V3" in df.columns:
        df["V1_V3_Interaction"] = df["V1"] * df["V3"]
    if "V2" in df.columns and "V3" in df.columns:
        df["V2_V3_Interaction"] = df["V2"] * df["V3"]
    return df


def add_statistical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add statistical features from PCA components"""
    df = df.copy()
    v_cols = [col for col in df.columns if col.startswith("V")]

    if v_cols:
        df["V_Mean"] = df[v_cols].mean(axis=1)
        df["V_Std"] = df[v_cols].std(axis=1)
        df["V_Sum_Abs"] = np.abs(df[v_cols]).sum(axis=1)
        df["V_Max_Abs"] = np.abs(df[v_cols]).max(axis=1)

        # Magnitude of first 10 components
        top_v_cols = v_cols[:10]
        df["PCA_Magnitude"] = np.sqrt(sum(df[col] ** 2 for col in top_v_cols))

    return df


# Visualization functions
def plot_confusion_matrix(
    y_true: np.ndarray, y_pred: np.ndarray, save_path: Optional[Path] = None
):
    """
    Plot confusion matrix

    Args:
        y_true: True labels
        y_pred: Predicted labels
        save_path: Path to save figure (optional)
    """
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Normal", "Fraud"],
        yticklabels=["Normal", "Fraud"],
    )
    plt.title("Confusion Matrix")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logging.info(f"Confusion matrix saved to {save_path}")
    else:
        plt.show()


def plot_roc_curve(
    y_true: np.ndarray, y_prob: np.ndarray, save_path: Optional[Path] = None
):
    """
    Plot ROC curve

    Args:
        y_true: True labels
        y_prob: Predicted probabilities
        save_path: Path to save figure (optional)
    """
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f"ROC Curve (AUC = {auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--", label="Random Classifier")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()
    plt.grid(True, alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logging.info(f"ROC curve saved to {save_path}")
    else:
        plt.show()


def plot_precision_recall_curve(
    y_true: np.ndarray, y_prob: np.ndarray, save_path: Optional[Path] = None
):
    """
    Plot Precision-Recall curve

    Args:
        y_true: True labels
        y_prob: Predicted probabilities
        save_path: Path to save figure (optional)
    """
    precision, recall, _ = precision_recall_curve(y_true, y_prob)

    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, label="Precision-Recall Curve")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.legend()
    plt.grid(True, alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logging.info(f"Precision-Recall curve saved to {save_path}")
    else:
        plt.show()


def plot_feature_importance(
    feature_importance: pd.DataFrame, top_n: int = 20, save_path: Optional[Path] = None
):
    """
    Plot feature importance

    Args:
        feature_importance: DataFrame with 'feature' and 'importance' columns
        top_n: Number of top features to show
        save_path: Path to save figure (optional)
    """
    top_features = feature_importance.head(top_n)

    plt.figure(figsize=(10, 8))
    plt.barh(range(len(top_features)), top_features["importance"])
    plt.yticks(range(len(top_features)), top_features["feature"])
    plt.xlabel("Importance")
    plt.title(f"Top {top_n} Feature Importance")
    plt.gca().invert_yaxis()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logging.info(f"Feature importance plot saved to {save_path}")
    else:
        plt.show()


# Metrics calculation
def calculate_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray
) -> Dict[str, float]:
    """
    Calculate various classification metrics

    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_prob: Predicted probabilities

    Returns:
        Dictionary of metrics
    """
    from sklearn.metrics import (
        accuracy_score,
        precision_score,
        recall_score,
        f1_score,
        roc_auc_score,
        average_precision_score,
    )

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1_score": f1_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_prob),
        "avg_precision": average_precision_score(y_true, y_prob),
    }

    return metrics


def print_metrics(metrics: Dict[str, float], title: str = "Model Performance"):
    """
    Print metrics in formatted way

    Args:
        metrics: Dictionary of metrics
        title: Title for the metrics output
    """
    print("\n" + "=" * 60)
    print(f"{title}")
    print("=" * 60)
    for metric, value in metrics.items():
        print(f"  {metric.replace('_', ' ').title():<20}: {value:.4f}")
    print("=" * 60)


# Model persistence helpers
def save_model(model: Any, path: Path, metadata: Optional[Dict] = None):
    """
    Save model with metadata

    Args:
        model: Trained model
        path: Path to save model
        metadata: Additional metadata to save
    """
    import joblib

    # Save model
    joblib.dump(model, path)
    logging.info(f"Model saved to {path}")

    # Save metadata if provided
    if metadata:
        metadata_path = path.with_suffix(".metadata.json")
        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2)
        logging.info(f"Metadata saved to {metadata_path}")


def load_model(path: Path):
    """
    Load model from disk

    Args:
        path: Path to model file

    Returns:
        Loaded model
    """
    import joblib

    if not path.exists():
        raise FileNotFoundError(f"Model not found at {path}")

    model = joblib.load(path)
    logging.info(f"Model loaded from {path}")

    return model


# Hash utilities
def get_file_hash(file_path: Path, algorithm: str = "sha256") -> str:
    """
    Get hash of a file

    Args:
        file_path: Path to file
        algorithm: Hash algorithm (md5, sha256, etc.)

    Returns:
        Hash string
    """
    hash_func = hashlib.new(algorithm)

    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash_func.update(chunk)

    return hash_func.hexdigest()


def get_data_hash(df: pd.DataFrame) -> str:
    """
    Get hash of dataframe (for versioning)

    Args:
        df: Input dataframe

    Returns:
        Hash string
    """
    return hashlib.md5(pd.util.hash_pandas_object(df).values).hexdigest()


# Batch processing helpers
def chunk_data(data: List, chunk_size: int):
    """
    Split data into chunks for batch processing

    Args:
        data: List of items
        chunk_size: Size of each chunk

    Yields:
        Chunks of data
    """
    for i in range(0, len(data), chunk_size):
        yield data[i : i + chunk_size]


@timer
def process_batch(func, data: List, chunk_size: int = 100, **kwargs):
    """
    Process data in batches

    Args:
        func: Function to apply to each batch
        data: List of items to process
        chunk_size: Size of each batch
        **kwargs: Additional arguments for func

    Returns:
        List of results
    """
    results = []
    for chunk in chunk_data(data, chunk_size):
        batch_results = func(chunk, **kwargs)
        results.extend(batch_results)

    return results


# Environment helpers
def get_environment() -> str:
    """
    Get current environment

    Returns:
        Environment name (development, staging, production)
    """
    return os.getenv("ENVIRONMENT", "development")


def is_production() -> bool:
    """Check if running in production"""
    return get_environment() == "production"


def is_development() -> bool:
    """Check if running in development"""
    return get_environment() == "development"


# Serialization helpers
def dict_to_json(data: Dict, path: Path):
    """Save dictionary to JSON file"""
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=str)


def json_to_dict(path: Path) -> Dict:
    """Load JSON file to dictionary"""
    with open(path, "r") as f:
        return json.load(f)


# DataFrame helpers
def save_dataframe(df: pd.DataFrame, path: Path, format: str = "parquet"):
    """
    Save dataframe in efficient format

    Args:
        df: DataFrame to save
        path: Output path
        format: File format (parquet, csv, feather)
    """
    if format == "parquet":
        df.to_parquet(path, index=False)
    elif format == "feather":
        df.to_feather(path)
    else:
        df.to_csv(path, index=False)

    logging.info(f"DataFrame saved to {path} ({format})")


def load_dataframe(path: Path, format: str = "parquet") -> pd.DataFrame:
    """
    Load dataframe from file

    Args:
        path: Input path
        format: File format

    Returns:
        Loaded dataframe
    """
    if format == "parquet":
        return pd.read_parquet(path)
    elif format == "feather":
        return pd.read_feather(path)
    else:
        return pd.read_csv(path)


# Progress tracking
class ProgressTracker:
    """Simple progress tracker for long-running operations"""

    def __init__(self, total: int, description: str = "Progress"):
        self.total = total
        self.current = 0
        self.description = description
        self.start_time = time.time()

    def update(self, n: int = 1):
        """Update progress"""
        self.current += n
        if self.current % max(1, self.total // 100) == 0:
            self._print_progress()

    def _print_progress(self):
        """Print progress bar"""
        percent = self.current / self.total * 100
        elapsed = time.time() - self.start_time
        eta = (
            (elapsed / self.current) * (self.total - self.current)
            if self.current > 0
            else 0
        )

        bar_length = 50
        filled = int(bar_length * self.current / self.total)
        bar = "█" * filled + "░" * (bar_length - filled)

        print(
            f"\r{self.description}: |{bar}| {percent:.1f}% | {elapsed:.1f}s elapsed | ETA: {eta:.1f}s",
            end="",
        )

        if self.current >= self.total:
            print()  # New line when done

    def finish(self):
        """Mark progress as complete"""
        self.current = self.total
        self._print_progress()
        print(f"✓ {self.description} completed in {time.time() - self.start_time:.2f}s")


# Main function to test utils
if __name__ == "__main__":
    # Test logging
    logger = setup_logger("test", Path("logs/test.log"))
    logger.info("Testing utils module")

    # Test configuration
    from config import config

    config.display()

    print("\n✅ Utils module loaded successfully!")
