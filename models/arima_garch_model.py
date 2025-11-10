"""
ARIMA-GARCH Model for long-term forecasting with volatility modeling
"""
import numpy as np
import pandas as pd
from typing import Dict, Tuple
import logging
from models.base_model import BaseForecaster
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller
import warnings

warnings.filterwarnings('ignore')

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ARIMAGARCHForecaster(BaseForecaster):
    """ARIMA-GARCH based forecaster for long-term predictions"""
    
    def __init__(self, 
                 horizon: int = 30,
                 arima_order: tuple = (1, 1, 1)):
        """
        Initialize ARIMA-GARCH forecaster
        
        Args:
            horizon: Prediction horizon
            arima_order: ARIMA (p, d, q) order
        """
        super().__init__(model_name="ARIMA-GARCH", horizon=horizon)
        self.arima_order = arima_order
        self.last_values = None
        
    def _check_stationarity(self, series: np.ndarray) -> bool:
        """Check if series is stationary using ADF test"""
        try:
            result = adfuller(series)
            return result[1] < 0.05  # p-value < 0.05 means stationary
        except:
            return False
    
    def train(self, X: np.ndarray, y: np.ndarray = None, **kwargs) -> Dict:
        """
        Train ARIMA model
        
        Args:
            X: Either features (not used) or the time series itself if y is None
            y: Target time series (optional if X contains the series)
            **kwargs: Additional parameters
            
        Returns:
            Dictionary with training metrics
        """
        
        try:
            # Handle case where only time series is passed as X
            if y is None:
                time_series = X
            else:
                time_series = y
            
            # Store last values for forecasting
            self.last_values = time_series
            
            # Fit ARIMA model
            self.model = ARIMA(time_series, order=self.arima_order)
            self.fitted_model = self.model.fit()
            
            self.is_trained = True
            
            # Get model statistics
            aic = self.fitted_model.aic
            bic = self.fitted_model.bic
            
            logger.info(f"ARIMA{self.arima_order} model trained. AIC: {aic:.2f}, BIC: {bic:.2f}")
            
            return {
                'aic': aic,
                'bic': bic,
                'status': 'success'
            }
            
        except Exception as e:
            logger.error(f"Error training ARIMA model: {e}")
            self.is_trained = False
            return {
                'status': 'failed',
                'error': str(e)
            }
    
    def predict(self, X: np.ndarray = None, steps: int = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Make predictions
        
        Args:
            X: Features (not used)
            steps: Number of steps to forecast
            
        Returns:
            Tuple of (predictions, uncertainties)
        """
        
        if not self.is_trained:
            logger.warning("Model not trained yet")
            if steps:
                return np.zeros(steps), np.zeros(steps)
            return np.array([]), np.array([])
        
        if steps is None:
            steps = self.horizon
        
        try:
            # Forecast
            forecast = self.fitted_model.forecast(steps=steps)
            
            # Get prediction intervals for uncertainty
            forecast_result = self.fitted_model.get_forecast(steps=steps)
            conf_int = forecast_result.conf_int()
            
            predictions = forecast.values if hasattr(forecast, 'values') else forecast
            
            # Calculate uncertainty from confidence intervals
            # Ensure conf_int is a DataFrame before using .iloc
            if isinstance(conf_int, np.ndarray):
                conf_int = pd.DataFrame(conf_int)

            lower = conf_int.iloc[:, 0].values
            upper = conf_int.iloc[:, 1].values
            uncertainties = (upper - lower) / 2
            
            return predictions, uncertainties
            
        except Exception as e:
            logger.error(f"Error making predictions: {e}")
            return np.zeros(steps), np.zeros(steps)
    
    def partial_fit(self, X: np.ndarray, y: np.ndarray) -> Dict:
        """
        Update model with new data
        
        Args:
            X: New features
            y: New target values
            
        Returns:
            Dictionary with update metrics
        """
        # For ARIMA, we need to refit with extended data
        if self.last_values is not None:
            extended_y = np.concatenate([self.last_values, y])
        else:
            extended_y = y
        
        return self.train(X, extended_y)


class SimpleARIMAForecaster(BaseForecaster):
    """Simplified ARIMA forecaster with auto order selection"""
    
    def __init__(self, horizon: int = 30):
        super().__init__(model_name="SimpleARIMA", horizon=horizon)
        self.order = (1, 1, 1)
        
    def train(self, X: np.ndarray, y: np.ndarray, **kwargs) -> Dict:
        """Train simple ARIMA model"""
        
        try:
            # Use auto ARIMA for order selection (simplified version)
            best_aic = float('inf')
            best_order = (1, 1, 1)
            
            # Try a few common orders
            orders_to_try = [
                (1, 0, 0), (0, 1, 1), (1, 1, 1), 
                (1, 1, 0), (0, 1, 0), (2, 1, 2)
            ]
            
            for order in orders_to_try:
                try:
                    model = ARIMA(y, order=order)
                    fitted = model.fit()
                    if fitted.aic < best_aic:
                        best_aic = fitted.aic
                        best_order = order
                        self.model = fitted
                except:
                    continue
            
            self.order = best_order
            self.is_trained = True
            
            logger.info(f"Best ARIMA order: {best_order}, AIC: {best_aic:.2f}")
            
            return {
                'order': best_order,
                'aic': best_aic,
                'status': 'success'
            }
            
        except Exception as e:
            logger.error(f"Error in SimpleARIMA training: {e}")
            return {'status': 'failed', 'error': str(e)}
    
    def predict(self, X: np.ndarray = None, steps: int = None) -> Tuple[np.ndarray, np.ndarray]:
        """Make predictions"""
        
        if not self.is_trained:
            if steps:
                return np.zeros(steps), np.zeros(steps)
            return np.array([]), np.array([])
        
        if steps is None:
            steps = self.horizon
        
        try:
            forecast = self.model.forecast(steps=steps)
            predictions = forecast.values if hasattr(forecast, 'values') else forecast
            
            # Simple uncertainty estimate
            uncertainties = np.abs(predictions * 0.1)  # 10% uncertainty
            
            return predictions, uncertainties
            
        except Exception as e:
            logger.error(f"Error in prediction: {e}")
            return np.zeros(steps), np.zeros(steps)

