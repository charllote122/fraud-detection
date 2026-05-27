"""
Fraud Detection System
A production-ready machine learning system for credit card fraud detection
"""

__version__ = "1.0.0"
__author__ = "Your Name"
__description__ = "Real-time fraud detection with FastAPI and Streamlit"

from .config import config, Config, ModelConfig, DataConfig, APIConfig
from .utils import (
    setup_logger,
    timer,
    validate_dataframe,
    validate_transaction,
    calculate_metrics,
    save_model,
    load_model,
    ProgressTracker,
    plot_confusion_matrix,
    plot_roc_curve,
    plot_feature_importance,
)

__all__ = [
    "config",
    "Config",
    "ModelConfig",
    "DataConfig",
    "APIConfig",
    "setup_logger",
    "timer",
    "validate_dataframe",
    "validate_transaction",
    "calculate_metrics",
    "save_model",
    "load_model",
    "ProgressTracker",
    "plot_confusion_matrix",
    "plot_roc_curve",
    "plot_feature_importance",
]
