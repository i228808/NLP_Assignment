"""
Base model interface for all forecasting models
"""
from abc import ABC, abstractmethod
import numpy as np
import pandas as pd
from typing import Dict, Optional, Tuple
import joblib
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BaseForecaster(ABC):
    """Abstract base class for all forecasting models"""
    
    def __init__(self, model_name: str, horizon: int = 5):
        """
        Initialize forecaster
        
        Args:
            model_name: Name of the model
            horizon: Prediction horizon
        """
        self.model_name = model_name
        self.horizon = horizon
        self.model = None
        self.is_trained = False
        self.training_history = []
        self.feature_names = []
        
    @abstractmethod
    def train(self, X: np.ndarray, y: np.ndarray, **kwargs) -> Dict:
        """
        Train the model
        
        Args:
            X: Training features
            y: Training targets
            **kwargs: Additional training parameters
            
        Returns:
            Dictionary with training metrics
        """
        pass
    
    @abstractmethod
    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Make predictions
        
        Args:
            X: Features for prediction
            
        Returns:
            Tuple of (predictions, uncertainties)
        """
        pass
    
    def partial_fit(self, X: np.ndarray, y: np.ndarray) -> Dict:
        """
        Incrementally update the model
        
        Args:
            X: New training features
            y: New training targets
            
        Returns:
            Dictionary with update metrics
        """
        # Default implementation: full retrain
        return self.train(X, y)
    
    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict:
        """
        Evaluate model performance
        
        Args:
            X: Test features
            y: True values
            
        Returns:
            Dictionary with evaluation metrics
        """
        predictions, uncertainties = self.predict(X)
        
        mae = np.mean(np.abs(predictions - y))
        rmse = np.sqrt(np.mean((predictions - y) ** 2))
        mape = np.mean(np.abs((predictions - y) / (y + 1e-8))) * 100
        
        # Directional accuracy
        if len(y) > 1:
            y_direction = np.diff(y) > 0
            pred_direction = np.diff(predictions) > 0
            directional_accuracy = np.mean(y_direction == pred_direction) * 100
        else:
            directional_accuracy = 0
        
        return {
            'mae': mae,
            'rmse': rmse,
            'mape': mape,
            'directional_accuracy': directional_accuracy,
            'mean_uncertainty': np.mean(uncertainties) if uncertainties is not None else 0
        }
    
    def save(self, path: str):
        """Save model to disk"""
        try:
            joblib.dump({
                'model': self.model,
                'model_name': self.model_name,
                'horizon': self.horizon,
                'is_trained': self.is_trained,
                'feature_names': self.feature_names
            }, path)
            logger.info(f"Model saved to {path}")
        except Exception as e:
            logger.error(f"Error saving model: {e}")
    
    def load(self, path: str):
        """Load model from disk"""
        try:
            data = joblib.load(path)
            self.model = data['model']
            self.model_name = data['model_name']
            self.horizon = data['horizon']
            self.is_trained = data['is_trained']
            self.feature_names = data.get('feature_names', [])
            logger.info(f"Model loaded from {path}")
        except Exception as e:
            logger.error(f"Error loading model: {e}")
    
    def get_model_info(self) -> Dict:
        """Get model information"""
        return {
            'model_name': self.model_name,
            'horizon': self.horizon,
            'is_trained': self.is_trained,
            'n_features': len(self.feature_names) if self.feature_names else 0
        }

