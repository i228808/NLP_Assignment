"""
Configuration management for Adaptive FinTech Forecasting System
"""
import os
from typing import List
from pydantic_settings import BaseSettings
from dotenv import load_dotenv

load_dotenv()


class Settings(BaseSettings):
    """Application settings"""
    
    # Data Sources
    yahoo_finance_symbols: List[str] = ["AAPL", "GOOGL", "TSLA", "MSFT", "BTC-USD"]
    prediction_horizon: int = 5
    lookback_days: int = 365
    data_interval: str = "1d"
    
    # Model Settings
    batch_size: int = 32
    learning_rate: float = 0.001
    epochs: int = 100
    hidden_size: int = 128
    num_layers: int = 2
    dropout: float = 0.2
    
    # Meta-Learning
    meta_model_layers: int = 3
    meta_update_frequency: int = 10
    
    # Trading Settings
    initial_capital: float = 10000.0
    risk_per_trade: float = 0.02
    max_position_size: float = 0.3
    transaction_cost: float = 0.001
    
    # Drift Detection
    drift_threshold: float = 0.05
    min_detectors_agree: int = 2
    adwin_delta: float = 0.002
    page_hinkley_threshold: float = 50.0
    
    # Reinforcement Learning
    rl_algorithm: str = "PPO"
    rl_timesteps: int = 10000
    rl_learning_rate: float = 0.0003
    
    # Database (Optional)
    database_url: str = ""
    redis_url: str = ""
    
    # MLflow (Optional)
    mlflow_tracking_uri: str = ""
    mlflow_experiment_name: str = "adaptive_fintech"
    
    # Monitoring
    enable_monitoring: bool = True
    metrics_port: int = 8000
    
    # Logging
    log_level: str = "INFO"
    
    class Config:
        env_file = ".env"
        case_sensitive = False

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Parse symbols if provided as comma-separated string
        if isinstance(self.yahoo_finance_symbols, str):
            self.yahoo_finance_symbols = [s.strip() for s in self.yahoo_finance_symbols.split(',')]


# Global settings instance
settings = Settings()

