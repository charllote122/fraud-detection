"""
Configuration management for fraud detection system
Handles environment variables, settings, and configuration
"""

import os
from pathlib import Path
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field
from dotenv import load_dotenv
import json
import logging

# Load environment variables
load_dotenv()

# Setup logging
logger = logging.getLogger(__name__)


@dataclass
class ModelConfig:
    """Model configuration parameters"""

    # Model architecture
    model_type: str = "logistic_regression"
    random_state: int = 42
    max_iter: int = 1000

    # Hyperparameters (will be tuned)
    C: List[float] = field(default_factory=lambda: [0.001, 0.01, 0.1, 1, 10])
    penalty: List[str] = field(default_factory=lambda: ["l1", "l2"])
    solver: List[str] = field(default_factory=lambda: ["liblinear", "saga"])

    # Feature selection
    n_features: List[int] = field(default_factory=lambda: [20, 25, 30, 35])
    feature_selection_method: str = "f_classif"

    # Sampling
    smote_sampling_strategy: List[float] = field(
        default_factory=lambda: [0.2, 0.3, 0.4]
    )

    # Cross-validation
    cv_folds: int = 5
    scoring_metric: str = "roc_auc"

    def to_dict(self) -> Dict:
        """Convert config to dictionary"""
        return {
            "model_type": self.model_type,
            "random_state": self.random_state,
            "max_iter": self.max_iter,
            "C": self.C,
            "penalty": self.penalty,
            "solver": self.solver,
            "n_features": self.n_features,
            "feature_selection_method": self.feature_selection_method,
            "smote_sampling_strategy": self.smote_sampling_strategy,
            "cv_folds": self.cv_folds,
            "scoring_metric": self.scoring_metric,
        }


@dataclass
class DataConfig:
    """Data configuration parameters"""

    # Data paths
    raw_data_path: Path = Path("data/raw/creditcard.csv")
    processed_data_path: Path = Path("data/processed/")

    # Data splitting
    test_size: float = 0.3
    val_size: float = 0.15
    random_state: int = 42

    # Feature engineering
    outlier_cap_percentile: float = 0.99
    v_features_count: int = 28

    # Target column
    target_column: str = "Class"

    def to_dict(self) -> Dict:
        """Convert config to dictionary"""
        return {
            "raw_data_path": str(self.raw_data_path),
            "processed_data_path": str(self.processed_data_path),
            "test_size": self.test_size,
            "val_size": self.val_size,
            "random_state": self.random_state,
            "outlier_cap_percentile": self.outlier_cap_percentile,
            "target_column": self.target_column,
        }


@dataclass
class APIConfig:
    """API configuration parameters"""

    # Server settings
    host: str = os.getenv("API_HOST", "0.0.0.0")
    port: int = int(os.getenv("API_PORT", "8000"))
    reload: bool = os.getenv("ENVIRONMENT", "development") == "development"

    # Security
    api_key: Optional[str] = os.getenv("API_KEY", None)
    cors_origins: List[str] = field(default_factory=lambda: ["*"])

    # Performance
    max_batch_size: int = int(os.getenv("MAX_BATCH_SIZE", "1000"))
    request_timeout: int = int(os.getenv("REQUEST_TIMEOUT", "30"))
    workers: int = int(os.getenv("WORKERS", "1"))

    # Model
    model_path: Path = Path(
        os.getenv("MODEL_PATH", "models/fraud_detection_production.pkl")
    )
    model_version: str = os.getenv("MODEL_VERSION", "1.0.0")

    # Logging
    log_level: str = os.getenv("LOG_LEVEL", "INFO")
    log_file: Path = Path(os.getenv("LOG_FILE", "logs/api.log"))

    def to_dict(self) -> Dict:
        """Convert config to dictionary"""
        return {
            "host": self.host,
            "port": self.port,
            "reload": self.reload,
            "max_batch_size": self.max_batch_size,
            "request_timeout": self.request_timeout,
            "workers": self.workers,
            "model_path": str(self.model_path),
            "model_version": self.model_version,
            "log_level": self.log_level,
            "log_file": str(self.log_file),
        }


@dataclass
class FeatureConfig:
    """Feature engineering configuration"""

    # Time-based features
    time_features: List[str] = field(
        default_factory=lambda: [
            "Hour",
            "Is_Night",
            "Is_Early_Morning",
            "Is_Late_Night",
        ]
    )

    # Amount-based features
    amount_features: List[str] = field(
        default_factory=lambda: ["Log_Amount", "Amount_Sqrt", "Amount_Scaled"]
    )

    # Interaction features
    interaction_features: List[str] = field(
        default_factory=lambda: [
            "V1_V2_Interaction",
            "V1_V3_Interaction",
            "V2_V3_Interaction",
        ]
    )

    # Statistical features
    stat_features: List[str] = field(
        default_factory=lambda: [
            "V_Mean",
            "V_Std",
            "V_Sum_Abs",
            "V_Max_Abs",
            "PCA_Magnitude",
        ]
    )

    # Risk thresholds
    risk_thresholds: Dict[str, float] = field(
        default_factory=lambda: {"low": 0.2, "medium": 0.5, "high": 0.8}
    )

    def get_all_features(self) -> List[str]:
        """Get all feature names"""
        return (
            self.time_features
            + self.amount_features
            + self.interaction_features
            + self.stat_features
        )

    def get_risk_level(self, probability: float) -> str:
        """Get risk level based on probability"""
        if probability < self.risk_thresholds["low"]:
            return "Low"
        elif probability < self.risk_thresholds["medium"]:
            return "Medium"
        elif probability < self.risk_thresholds["high"]:
            return "High"
        else:
            return "Critical"


@dataclass
class LoggingConfig:
    """Logging configuration"""

    log_dir: Path = Path("logs")
    log_file: str = "fraud_detection.log"
    error_log_file: str = "errors.log"
    prediction_log_file: str = "predictions.log"

    log_format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    date_format: str = "%Y-%m-%d %H:%M:%S"

    console_logging: bool = True
    file_logging: bool = True
    json_logging: bool = False

    def __post_init__(self):
        """Create log directory if it doesn't exist"""
        self.log_dir.mkdir(parents=True, exist_ok=True)


class Config:
    """Main configuration class combining all configs"""

    def __init__(self):
        self.model = ModelConfig()
        self.data = DataConfig()
        self.api = APIConfig()
        self.features = FeatureConfig()
        self.logging = LoggingConfig()

    def save(self, path: Path = Path("config.json")):
        """Save configuration to JSON file"""
        config_dict = {
            "model": self.model.to_dict(),
            "data": self.data.to_dict(),
            "api": self.api.to_dict(),
            "features": {
                "time_features": self.features.time_features,
                "amount_features": self.features.amount_features,
                "interaction_features": self.features.interaction_features,
                "stat_features": self.features.stat_features,
                "risk_thresholds": self.features.risk_thresholds,
            },
            "logging": {
                "log_dir": str(self.logging.log_dir),
                "log_file": self.logging.log_file,
                "error_log_file": self.logging.error_log_file,
                "prediction_log_file": self.logging.prediction_log_file,
            },
        }

        with open(path, "w") as f:
            json.dump(config_dict, f, indent=2)

        logger.info(f"Configuration saved to {path}")

    @classmethod
    def load(cls, path: Path = Path("config.json")):
        """Load configuration from JSON file"""
        if not path.exists():
            logger.warning(f"Config file {path} not found, using defaults")
            return cls()

        with open(path, "r") as f:
            config_dict = json.load(f)

        config = cls()
        # Update config with loaded values
        # (Implementation depends on how deep you want to merge)

        return config

    def display(self):
        """Display current configuration"""
        print("=" * 60)
        print("CURRENT CONFIGURATION")
        print("=" * 60)
        print("\n📊 Model Configuration:")
        for key, value in self.model.to_dict().items():
            print(f"  {key}: {value}")

        print("\n💾 Data Configuration:")
        for key, value in self.data.to_dict().items():
            print(f"  {key}: {value}")

        print("\n🌐 API Configuration:")
        for key, value in self.api.to_dict().items():
            print(f"  {key}: {value}")

        print("\n🔧 Feature Configuration:")
        print(f"  Total features: {len(self.features.get_all_features())}")
        print(f"  Risk thresholds: {self.features.risk_thresholds}")


# Global config instance
config = Config()
