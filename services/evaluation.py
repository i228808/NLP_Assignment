"""
Continuous Evaluation and Monitoring Service
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Optional
from collections import deque
import logging
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ContinuousEvaluator:
    """
    Continuously evaluate model predictions
    """
    
    def __init__(self, window_size: int = 100):
        """
        Initialize evaluator
        
        Args:
            window_size: Window size for rolling metrics
        """
        self.window_size = window_size
        
        # Metrics history
        self.predictions_history = deque(maxlen=window_size * 10)
        self.actuals_history = deque(maxlen=window_size * 10)
        self.timestamps = deque(maxlen=window_size * 10)
        
        # Performance metrics over time
        self.mae_history = deque(maxlen=window_size)
        self.rmse_history = deque(maxlen=window_size)
        self.mape_history = deque(maxlen=window_size)
        self.directional_accuracy_history = deque(maxlen=window_size)
        
    def evaluate_prediction(self, 
                           prediction: float, 
                           actual: float, 
                           timestamp: Optional[datetime] = None) -> Dict:
        """
        Evaluate a single prediction
        
        Args:
            prediction: Predicted value
            actual: Actual value
            timestamp: Timestamp of prediction
            
        Returns:
            Dictionary with metrics
        """
        
        if timestamp is None:
            timestamp = datetime.now()
        
        # Store values
        self.predictions_history.append(prediction)
        self.actuals_history.append(actual)
        self.timestamps.append(timestamp)
        
        # Calculate metrics
        error = abs(prediction - actual)
        squared_error = (prediction - actual) ** 2
        percentage_error = abs((prediction - actual) / (actual + 1e-8)) * 100
        
        # Update rolling metrics
        if len(self.predictions_history) >= 2:
            recent_preds = list(self.predictions_history)[-self.window_size:]
            recent_actuals = list(self.actuals_history)[-self.window_size:]
            
            mae = np.mean(np.abs(np.array(recent_preds) - np.array(recent_actuals)))
            rmse = np.sqrt(np.mean((np.array(recent_preds) - np.array(recent_actuals)) ** 2))
            mape = np.mean(np.abs((np.array(recent_preds) - np.array(recent_actuals)) / 
                                  (np.array(recent_actuals) + 1e-8))) * 100
            
            # Directional accuracy
            if len(recent_preds) > 1:
                pred_direction = np.diff(recent_preds) > 0
                actual_direction = np.diff(recent_actuals) > 0
                dir_accuracy = np.mean(pred_direction == actual_direction) * 100
            else:
                dir_accuracy = 0
            
            self.mae_history.append(mae)
            self.rmse_history.append(rmse)
            self.mape_history.append(mape)
            self.directional_accuracy_history.append(dir_accuracy)
        
        return {
            'error': error,
            'squared_error': squared_error,
            'percentage_error': percentage_error,
            'rolling_mae': self.mae_history[-1] if self.mae_history else error,
            'rolling_rmse': self.rmse_history[-1] if self.rmse_history else np.sqrt(squared_error),
            'rolling_mape': self.mape_history[-1] if self.mape_history else percentage_error,
            'timestamp': timestamp
        }
    
    def get_current_metrics(self) -> Dict:
        """Get current performance metrics"""
        
        if not self.predictions_history:
            return {}
        
        recent_preds = np.array(list(self.predictions_history)[-self.window_size:])
        recent_actuals = np.array(list(self.actuals_history)[-self.window_size:])
        
        mae = np.mean(np.abs(recent_preds - recent_actuals))
        rmse = np.sqrt(np.mean((recent_preds - recent_actuals) ** 2))
        mape = np.mean(np.abs((recent_preds - recent_actuals) / (recent_actuals + 1e-8))) * 100
        
        # Directional accuracy
        if len(recent_preds) > 1:
            pred_direction = np.diff(recent_preds) > 0
            actual_direction = np.diff(recent_actuals) > 0
            directional_accuracy = np.mean(pred_direction == actual_direction) * 100
        else:
            directional_accuracy = 0
        
        # R-squared
        ss_res = np.sum((recent_actuals - recent_preds) ** 2)
        ss_tot = np.sum((recent_actuals - np.mean(recent_actuals)) ** 2)
        r_squared = 1 - (ss_res / (ss_tot + 1e-8))
        
        return {
            'mae': mae,
            'rmse': rmse,
            'mape': mape,
            'directional_accuracy': directional_accuracy,
            'r_squared': r_squared,
            'num_predictions': len(self.predictions_history)
        }
    
    def get_metrics_trend(self) -> Dict:
        """Get trend in metrics over time"""
        
        if len(self.mae_history) < 10:
            return {'trend': 'insufficient_data'}
        
        recent_mae = np.mean(list(self.mae_history)[-20:])
        older_mae = np.mean(list(self.mae_history)[-40:-20]) if len(self.mae_history) >= 40 else recent_mae
        
        if recent_mae < older_mae * 0.95:
            trend = 'improving'
        elif recent_mae > older_mae * 1.05:
            trend = 'degrading'
        else:
            trend = 'stable'
        
        return {
            'trend': trend,
            'recent_mae': recent_mae,
            'older_mae': older_mae,
            'change_percent': ((recent_mae - older_mae) / older_mae * 100) if older_mae > 0 else 0
        }
    
    def check_performance_alerts(self, thresholds: Dict) -> List[Dict]:
        """
        Check for performance alerts
        
        Args:
            thresholds: Dictionary with metric thresholds
            
        Returns:
            List of alerts
        """
        alerts = []
        current_metrics = self.get_current_metrics()
        
        # Check MAE threshold
        if 'mae' in thresholds and current_metrics.get('mae', 0) > thresholds['mae']:
            alerts.append({
                'type': 'MAE_THRESHOLD_EXCEEDED',
                'severity': 'warning',
                'message': f"MAE {current_metrics['mae']:.4f} exceeds threshold {thresholds['mae']:.4f}"
            })
        
        # Check MAPE threshold
        if 'mape' in thresholds and current_metrics.get('mape', 0) > thresholds['mape']:
            alerts.append({
                'type': 'MAPE_THRESHOLD_EXCEEDED',
                'severity': 'warning',
                'message': f"MAPE {current_metrics['mape']:.2f}% exceeds threshold {thresholds['mape']:.2f}%"
            })
        
        # Check directional accuracy
        if 'directional_accuracy' in thresholds:
            dir_acc = current_metrics.get('directional_accuracy', 100)
            if dir_acc < thresholds['directional_accuracy']:
                alerts.append({
                    'type': 'LOW_DIRECTIONAL_ACCURACY',
                    'severity': 'critical',
                    'message': f"Directional accuracy {dir_acc:.2f}% below threshold {thresholds['directional_accuracy']:.2f}%"
                })
        
        return alerts
    
    def get_predictions_dataframe(self) -> pd.DataFrame:
        """Get predictions as DataFrame"""
        
        if not self.predictions_history:
            return pd.DataFrame()
        
        return pd.DataFrame({
            'timestamp': list(self.timestamps),
            'prediction': list(self.predictions_history),
            'actual': list(self.actuals_history),
            'error': [abs(p - a) for p, a in zip(self.predictions_history, self.actuals_history)]
        })


class ModelComparison:
    """Compare performance of multiple models"""
    
    def __init__(self):
        self.model_evaluators = {}
    
    def add_model(self, model_name: str, evaluator: ContinuousEvaluator):
        """Add model evaluator"""
        self.model_evaluators[model_name] = evaluator
    
    def compare_models(self) -> pd.DataFrame:
        """Compare all models"""
        
        comparison_data = []
        
        for model_name, evaluator in self.model_evaluators.items():
            metrics = evaluator.get_current_metrics()
            metrics['model_name'] = model_name
            comparison_data.append(metrics)
        
        df = pd.DataFrame(comparison_data)
        
        if not df.empty and 'model_name' in df.columns:
            df = df.set_index('model_name')
        
        return df
    
    def get_best_model(self, metric: str = 'mae') -> str:
        """Get best performing model"""
        
        comparison = self.compare_models()
        
        if comparison.empty or metric not in comparison.columns:
            return None
        
        if metric in ['mae', 'rmse', 'mape']:
            # Lower is better
            best_model = comparison[metric].idxmin()
        else:
            # Higher is better
            best_model = comparison[metric].idxmax()
        
        return best_model


class PerformanceDashboardData:
    """Prepare data for performance dashboard"""
    
    @staticmethod
    def prepare_metrics_timeseries(evaluator: ContinuousEvaluator) -> Dict:
        """Prepare time series data for metrics"""
        
        if not evaluator.timestamps:
            return {}
        
        return {
            'timestamps': [ts.isoformat() for ts in evaluator.timestamps],
            'mae': list(evaluator.mae_history),
            'rmse': list(evaluator.rmse_history),
            'mape': list(evaluator.mape_history),
            'directional_accuracy': list(evaluator.directional_accuracy_history)
        }
    
    @staticmethod
    def prepare_prediction_vs_actual(evaluator: ContinuousEvaluator) -> Dict:
        """Prepare prediction vs actual data"""
        
        return {
            'timestamps': [ts.isoformat() for ts in evaluator.timestamps],
            'predictions': list(evaluator.predictions_history),
            'actuals': list(evaluator.actuals_history)
        }
    
    @staticmethod
    def prepare_error_distribution(evaluator: ContinuousEvaluator, bins: int = 50) -> Dict:
        """Prepare error distribution data"""
        
        if not evaluator.predictions_history:
            return {}
        
        errors = np.array(list(evaluator.predictions_history)) - np.array(list(evaluator.actuals_history))
        
        hist, bin_edges = np.histogram(errors, bins=bins)
        
        return {
            'counts': hist.tolist(),
            'bin_edges': bin_edges.tolist(),
            'mean_error': float(np.mean(errors)),
            'std_error': float(np.std(errors))
        }


class AlertSystem:
    """Alert system for performance monitoring"""
    
    def __init__(self):
        self.alerts = deque(maxlen=1000)
        self.alert_callbacks = []
    
    def register_callback(self, callback):
        """Register alert callback function"""
        self.alert_callbacks.append(callback)
    
    def trigger_alert(self, alert: Dict):
        """Trigger an alert"""
        
        alert['timestamp'] = datetime.now()
        self.alerts.append(alert)
        
        logger.warning(f"ALERT: {alert.get('message', 'Unknown alert')}")
        
        # Call registered callbacks
        for callback in self.alert_callbacks:
            try:
                callback(alert)
            except Exception as e:
                logger.error(f"Error in alert callback: {e}")
    
    def get_recent_alerts(self, n: int = 10) -> List[Dict]:
        """Get recent alerts"""
        return list(self.alerts)[-n:]
    
    def clear_alerts(self):
        """Clear all alerts"""
        self.alerts.clear()

