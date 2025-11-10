"""
Prophet Model for long-term forecasting (1-3 months)
"""
import numpy as np
import pandas as pd
from typing import Dict, Tuple
import logging
from models.base_model import BaseForecaster
from prophet import Prophet

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ProphetForecaster(BaseForecaster):
    """Prophet-based forecaster for long-term predictions"""
    
    def __init__(self, horizon: int = 30):
        super().__init__(model_name="Prophet", horizon=horizon)
        self.dates = None
        
    def train(self, X: np.ndarray, y: np.ndarray, dates: pd.Series = None, **kwargs) -> Dict:
        """
        Train Prophet model
        
        Args:
            X: Features (not used by Prophet, but kept for interface compatibility)
            y: Target values
            dates: Date series
            **kwargs: Additional parameters
            
        Returns:
            Dictionary with training metrics
        """
        
        if dates is None:
            # Create synthetic dates
            dates = pd.date_range(end=pd.Timestamp.now(), periods=len(y), freq='D')
        
        self.dates = dates
        
        # Prepare data for Prophet
        df = pd.DataFrame({
            'ds': dates,
            'y': y
        })
        
        # Initialize and fit Prophet model
        self.model = Prophet(
            daily_seasonality=True,
            weekly_seasonality=True,
            yearly_seasonality=True,
            changepoint_prior_scale=0.05
        )
        
        try:
            self.model.fit(df)
            self.is_trained = True
            logger.info("Prophet model trained successfully")
            return {'status': 'success'}
        except Exception as e:
            logger.error(f"Error training Prophet model: {e}")
            return {'status': 'failed', 'error': str(e)}
    
    def predict(self, X: np.ndarray = None, periods: int = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Make predictions
        
        Args:
            X: Features (not used)
            periods: Number of periods to forecast
            
        Returns:
            Tuple of (predictions, uncertainties)
        """
        
        if not self.is_trained:
            logger.warning("Model not trained yet")
            if periods:
                return np.zeros(periods), np.zeros(periods)
            return np.array([]), np.array([])
        
        if periods is None:
            periods = self.horizon
        
        # Create future dataframe
        future = self.model.make_future_dataframe(periods=periods)
        
        # Make predictions
        forecast = self.model.predict(future)
        
        # Extract predictions and uncertainty
        predictions = forecast['yhat'].values[-periods:]
        
        # Uncertainty from prediction intervals
        lower = forecast['yhat_lower'].values[-periods:]
        upper = forecast['yhat_upper'].values[-periods:]
        uncertainties = (upper - lower) / 2
        
        return predictions, uncertainties
    
    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict:
        """Evaluate model (custom implementation for Prophet)"""
        
        predictions, _ = self.predict(periods=len(y))
        
        if len(predictions) != len(y):
            predictions = predictions[:len(y)]
        
        mae = np.mean(np.abs(predictions - y))
        rmse = np.sqrt(np.mean((predictions - y) ** 2))
        mape = np.mean(np.abs((predictions - y) / (y + 1e-8))) * 100
        
        return {
            'mae': mae,
            'rmse': rmse,
            'mape': mape
        }

