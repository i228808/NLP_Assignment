"""
Model Orchestrator - Complete System Integration
Coordinates data pipeline, models, drift detection, meta-learning, and predictions
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
import logging
from datetime import datetime
from collections import defaultdict

from services.data_pipeline import DataPipeline
from services.drift_detection import ComprehensiveDriftDetectionSystem
from services.meta_learning import MetaLearningOrchestrator
from models.lstm_model import LSTMForecaster
from models.gru_model import GRUForecaster
from models.transformer_model import TransformerForecaster
from models.prophet_model import ProphetForecaster
from models.arima_garch_model import ARIMAGARCHForecaster

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelOrchestrator:
    """
    Complete orchestrator that manages the entire forecasting system:
    - Data Pipeline
    - Model Ensemble (LSTM, GRU, Transformer, Prophet, ARIMA)
    - Drift Detection
    - Meta-Learning
    - Adaptive Model Selection
    """
    
    def __init__(self, 
                 symbols: List[str],
                 horizon: int = 5,
                 enable_drift_detection: bool = True,
                 enable_meta_learning: bool = True):
        """
        Initialize the complete orchestrator
        
        Args:
            symbols: List of stock/crypto symbols to forecast
            horizon: Forecast horizon in days
            enable_drift_detection: Enable drift detection
            enable_meta_learning: Enable meta-learning for model selection
        """
        self.symbols = symbols
        self.horizon = horizon
        self.enable_drift_detection = enable_drift_detection
        self.enable_meta_learning = enable_meta_learning
        
        # Initialize data pipeline
        self.data_pipeline = DataPipeline(symbols)
        logger.info(f"Initialized data pipeline for {len(symbols)} symbols")
        
        # Initialize model ensemble
        self.models = self._initialize_models()
        self.model_names = list(self.models.keys())
        logger.info(f"Initialized {len(self.models)} models: {self.model_names}")
        
        # Initialize drift detection (per symbol)
        if enable_drift_detection:
            self.drift_detectors = {
                symbol: ComprehensiveDriftDetectionSystem()
                for symbol in symbols
            }
            logger.info("Drift detection enabled")
        
        # Initialize meta-learning (per symbol)
        if enable_meta_learning:
            self.meta_learners = {
                symbol: MetaLearningOrchestrator(model_names=self.model_names)
                for symbol in symbols
            }
            logger.info("Meta-learning enabled")
        
        # Performance tracking
        self.performance_history = defaultdict(lambda: defaultdict(list))
        self.training_status = {symbol: {} for symbol in symbols}
        
    def _initialize_models(self) -> Dict:
        """Initialize all forecasting models"""
        return {
            'LSTM': LSTMForecaster(
                horizon=self.horizon,
                sequence_length=10,
                hidden_size=64,
                num_layers=2
            ),
            'GRU': GRUForecaster(
                horizon=self.horizon,
                sequence_length=10,
                hidden_size=64,
                num_layers=2
            ),
            'Transformer': TransformerForecaster(
                horizon=self.horizon,
                sequence_length=10,
                d_model=64,
                nhead=4,
                num_layers=2
            ),
            'Prophet': ProphetForecaster(horizon=self.horizon),
            'ARIMA': ARIMAGARCHForecaster(
                horizon=self.horizon,
                arima_order=(1, 0, 1)
            )
        }
    
    def train_all_models(self, 
                        symbol: str,
                        epochs: int = 50,
                        batch_size: int = 32) -> Dict:
        """
        Train all models for a given symbol
        
        Args:
            symbol: Stock symbol
            epochs: Training epochs for deep learning models
            batch_size: Batch size for deep learning models
            
        Returns:
            Dictionary with training results
        """
        logger.info(f"="*60)
        logger.info(f"Training all models for {symbol}")
        logger.info(f"="*60)
        
        # Get training data
        data = self.data_pipeline.get_training_data(symbol, validation_split=0.2)
        train_df = data['train']
        val_df = data['val']
        
        # Clean data
        features = self.data_pipeline.get_feature_names(train_df)
        target_col = f'target_return_{self.horizon}'
        
        train_df = train_df.replace([np.inf, -np.inf], np.nan).dropna(subset=[target_col])
        val_df = val_df.replace([np.inf, -np.inf], np.nan).dropna(subset=[target_col])
        
        train_df[features] = train_df[features].fillna(0)
        val_df[features] = val_df[features].fillna(0)
        
        X_train = train_df[features].values
        y_train = train_df[target_col].values
        X_val = val_df[features].values
        y_val = val_df[target_col].values
        
        logger.info(f"Training data: {X_train.shape[0]} samples")
        logger.info(f"Validation data: {X_val.shape[0]} samples")
        logger.info(f"Features: {X_train.shape[1]}")
        
        results = {}
        
        # Train deep learning models
        for name in ['LSTM', 'GRU', 'Transformer']:
            logger.info(f"\nTraining {name}...")
            try:
                history = self.models[name].train(
                    X_train, y_train,
                    epochs=epochs,
                    batch_size=batch_size
                )
                
                # Evaluate
                predictions, _ = self.models[name].predict(X_val)
                mask = predictions != 0
                
                if mask.sum() > 0:
                    from sklearn.metrics import mean_squared_error, mean_absolute_error
                    mse = mean_squared_error(y_val[mask], predictions[mask])
                    mae = mean_absolute_error(y_val[mask], predictions[mask])
                    
                    results[name] = {
                        'status': 'success',
                        'mse': mse,
                        'mae': mae,
                        'valid_predictions': int(mask.sum())
                    }
                    logger.info(f"  ✓ {name} trained - MSE: {mse:.6f}, MAE: {mae:.6f}")
                else:
                    results[name] = {'status': 'failed', 'reason': 'no valid predictions'}
                    logger.warning(f"  ✗ {name} - no valid predictions")
                    
            except Exception as e:
                results[name] = {'status': 'failed', 'error': str(e)}
                logger.error(f"  ✗ {name} failed: {e}")
        
        # Train Prophet (requires dates)
        logger.info(f"\nTraining Prophet...")
        try:
            prophet_df = train_df[['date', target_col]].copy()
            prophet_df = prophet_df.rename(columns={'date': 'ds', target_col: 'y'})
            
            if hasattr(prophet_df['ds'].dtype, 'tz') and prophet_df['ds'].dt.tz is not None:
                prophet_df['ds'] = prophet_df['ds'].dt.tz_localize(None)
            
            history = self.models['Prophet'].train(prophet_df)
            
            if history.get('status') == 'success':
                results['Prophet'] = {'status': 'success'}
                logger.info(f"  ✓ Prophet trained successfully")
            else:
                results['Prophet'] = history
                logger.warning(f"  ✗ Prophet training failed")
                
        except Exception as e:
            results['Prophet'] = {'status': 'failed', 'error': str(e)}
            logger.error(f"  ✗ Prophet failed: {e}")
        
        # Train ARIMA
        logger.info(f"\nTraining ARIMA...")
        try:
            returns = train_df['returns'].dropna().values
            history = self.models['ARIMA'].train(returns)
            
            if history.get('status') == 'success':
                results['ARIMA'] = {'status': 'success', 'aic': history.get('aic')}
                logger.info(f"  ✓ ARIMA trained - AIC: {history.get('aic', 0):.2f}")
            else:
                results['ARIMA'] = history
                logger.warning(f"  ✗ ARIMA training failed")
                
        except Exception as e:
            results['ARIMA'] = {'status': 'failed', 'error': str(e)}
            logger.error(f"  ✗ ARIMA failed: {e}")
        
        # Store training status
        self.training_status[symbol] = results
        
        # Summary
        successful = sum(1 for r in results.values() if r.get('status') == 'success')
        logger.info(f"\n{'='*60}")
        logger.info(f"Training complete: {successful}/{len(results)} models successful")
        logger.info(f"{'='*60}")
        
        return results
    
    def predict_ensemble(self, 
                        symbol: str,
                        method: str = 'weighted_average') -> Dict:
        """
        Make ensemble prediction using all models
        
        Args:
            symbol: Stock symbol
            method: Ensemble method ('weighted_average', 'best_model', 'meta_learning')
            
        Returns:
            Dictionary with predictions and metadata
        """
        # Get current data
        df = self.data_pipeline.get_inference_data(symbol, lookback_days=100)
        
        if df.empty:
            logger.warning(f"No data available for {symbol}")
            return {'error': 'no_data'}
        
        features = self.data_pipeline.get_feature_names(df)
        
        # Clean data
        df = df.replace([np.inf, -np.inf], np.nan)
        df[features] = df[features].fillna(0)
        X = df[features].values
        
        # Get predictions from all models
        predictions = {}
        uncertainties = {}
        
        for name, model in self.models.items():
            if not model.is_trained:
                logger.warning(f"{name} not trained for {symbol}")
                continue
            
            try:
                if name in ['LSTM', 'GRU', 'Transformer']:
                    pred, unc = model.predict(X)
                    # Take last valid prediction
                    mask = pred != 0
                    if mask.sum() > 0:
                        predictions[name] = pred[mask][-1]
                        uncertainties[name] = unc[mask][-1]
                    else:
                        continue
                        
                elif name == 'Prophet':
                    pred, unc = model.predict(periods=self.horizon)
                    predictions[name] = pred[0]  # Next day
                    uncertainties[name] = unc[0]
                    
                elif name == 'ARIMA':
                    pred, unc = model.predict(steps=self.horizon)
                    predictions[name] = pred[0]  # Next day
                    uncertainties[name] = unc[0]
                    
            except Exception as e:
                logger.error(f"Error getting prediction from {name}: {e}")
                continue
        
        if not predictions:
            return {'error': 'no_predictions'}
        
        # Ensemble methods
        if method == 'simple_average':
            final_prediction = np.mean(list(predictions.values()))
            final_uncertainty = np.mean(list(uncertainties.values()))
            weights = {name: 1.0/len(predictions) for name in predictions.keys()}
            
        elif method == 'weighted_average':
            # Weight by inverse uncertainty
            inv_unc = {name: 1.0 / (uncertainties[name] + 1e-8) 
                      for name in predictions.keys()}
            total_weight = sum(inv_unc.values())
            weights = {name: inv_unc[name] / total_weight for name in predictions.keys()}
            
            final_prediction = sum(predictions[name] * weights[name] 
                                 for name in predictions.keys())
            final_uncertainty = sum(uncertainties[name] * weights[name] 
                                  for name in predictions.keys())
            
        elif method == 'best_model':
            # Use model with lowest recent error
            if symbol in self.performance_history:
                best_model = min(predictions.keys(),
                               key=lambda m: np.mean(self.performance_history[symbol].get(m, [1.0])[-10:]))
                final_prediction = predictions[best_model]
                final_uncertainty = uncertainties[best_model]
                weights = {name: 1.0 if name == best_model else 0.0 
                          for name in predictions.keys()}
            else:
                # Fallback to simple average
                final_prediction = np.mean(list(predictions.values()))
                final_uncertainty = np.mean(list(uncertainties.values()))
                weights = {name: 1.0/len(predictions) for name in predictions.keys()}
        
        else:
            raise ValueError(f"Unknown ensemble method: {method}")
        
        return {
            'symbol': symbol,
            'prediction': final_prediction,
            'uncertainty': final_uncertainty,
            'individual_predictions': predictions,
            'individual_uncertainties': uncertainties,
            'weights': weights,
            'method': method,
            'timestamp': datetime.now().isoformat()
        }
    
    def update_with_actual(self, 
                          symbol: str,
                          actual_value: float):
        """
        Update models with actual value for adaptive learning
        
        Args:
            symbol: Stock symbol
            actual_value: Actual observed value
        """
        # Update performance history for each model
        last_predictions = self.performance_history[symbol].get('last_predictions', {})
        
        for model_name, prediction in last_predictions.items():
            error = abs(prediction - actual_value)
            self.performance_history[symbol][model_name].append(error)
        
        # Update drift detector
        if self.enable_drift_detection and symbol in self.drift_detectors:
            # Use average error as drift signal
            if last_predictions:
                avg_error = np.mean([abs(p - actual_value) for p in last_predictions.values()])
                result = self.drift_detectors[symbol].update(avg_error)
                
                if result['should_retrain']:
                    logger.warning(f"Drift detected for {symbol}! Retraining recommended.")
                    logger.info(f"  Reason: {result['retraining_stats']}")
    
    def get_system_status(self, symbol: str) -> Dict:
        """Get complete system status for a symbol"""
        status = {
            'symbol': symbol,
            'timestamp': datetime.now().isoformat(),
            'models': {}
        }
        
        # Model status
        for name, model in self.models.items():
            status['models'][name] = {
                'trained': model.is_trained,
                'training_result': self.training_status.get(symbol, {}).get(name, {})
            }
            
            # Add recent performance if available
            if symbol in self.performance_history and name in self.performance_history[symbol]:
                recent_errors = self.performance_history[symbol][name][-10:]
                if recent_errors:
                    status['models'][name]['recent_mae'] = np.mean(recent_errors)
        
        # Drift detection status
        if self.enable_drift_detection and symbol in self.drift_detectors:
            status['drift_detection'] = self.drift_detectors[symbol].get_full_status()
        
        # Data pipeline status
        quality = self.data_pipeline.analyze_data_quality(
            self.data_pipeline.get_processed_data(symbol, include_sentiment=False)
        )
        status['data_quality'] = quality
        
        return status
    
    def get_model_rankings(self, symbol: str) -> List[Tuple[str, float]]:
        """Get models ranked by recent performance"""
        if symbol not in self.performance_history:
            return []
        
        rankings = []
        for name in self.model_names:
            if name in self.performance_history[symbol]:
                recent_errors = self.performance_history[symbol][name][-10:]
                if recent_errors:
                    avg_error = np.mean(recent_errors)
                    rankings.append((name, avg_error))
        
        # Sort by error (lower is better)
        rankings.sort(key=lambda x: x[1])
        return rankings


if __name__ == "__main__":
    # Example usage
    print("="*70)
    print("Model Orchestrator - System Integration")
    print("="*70)
    
    # Initialize orchestrator
    orchestrator = ModelOrchestrator(
        symbols=['AAPL'],
        horizon=5,
        enable_drift_detection=True,
        enable_meta_learning=True
    )
    
    # Train all models
    print("\nTraining all models...")
    results = orchestrator.train_all_models('AAPL', epochs=20)
    
    # Make ensemble prediction
    print("\nMaking ensemble prediction...")
    prediction = orchestrator.predict_ensemble('AAPL', method='weighted_average')
    
    if 'prediction' in prediction:
        print(f"\n✓ Ensemble Prediction: {prediction['prediction']:.4f}")
        print(f"  Uncertainty: ±{prediction['uncertainty']:.4f}")
        print(f"\n  Individual predictions:")
        for name, pred in prediction['individual_predictions'].items():
            weight = prediction['weights'][name]
            print(f"    {name}: {pred:.4f} (weight: {weight:.3f})")
    
    # System status
    print("\nSystem Status:")
    status = orchestrator.get_system_status('AAPL')
    print(f"  Trained models: {sum(1 for m in status['models'].values() if m['trained'])}/{len(status['models'])}")

