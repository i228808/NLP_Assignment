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

# from config import settings # Moved import - this line will be removed/commented out
from services.data_pipeline import DataPipeline
from services.drift_detection import ComprehensiveDriftDetectionSystem
from services.meta_learning import MetaLearningOrchestrator
from models.lstm_model import LSTMForecaster
from models.gru_model import GRUForecaster
from models.transformer_model import TransformerForecaster
from models.prophet_model import ProphetForecaster
from models.arima_garch_model import ARIMAGARCHForecaster
from services.portfolio_manager import PortfolioManager

# Import settings here, but primarily pass it to the orchestrator for clarity
from config import settings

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
                 settings_obj, # Moved to be a required parameter after symbols
                 horizon: int = 5,
                 enable_drift_detection: bool = True,
                 enable_meta_learning: bool = True,
                 model_save_dir: str = "saved_models"):
        """
        Initialize the complete orchestrator
        
        Args:
            symbols: List of stock/crypto symbols to forecast
            settings_obj: The settings object from config.py (REQUIRED)
            horizon: Forecast horizon in days
            enable_drift_detection: Enable drift detection
            enable_meta_learning: Enable meta-learning for model selection
            model_save_dir: Directory to save/load models
        """
        self.symbols = symbols
        self.horizon = horizon
        self.model_save_dir = model_save_dir
        self.settings = settings_obj # Directly assign, no fallback
        logger.info(f"[DEBUG_ORCH_INIT] ModelOrchestrator initialized. self.settings: {self.settings}, lookback_days: {getattr(self.settings, 'lookback_days', 'N/A')}") # DEBUG
        
        # Create model save directory
        import os
        os.makedirs(model_save_dir, exist_ok=True)
        self.enable_drift_detection = enable_drift_detection
        self.enable_meta_learning = enable_meta_learning
        
        # Initialize data pipeline
        self.data_pipeline = DataPipeline(symbols)
        logger.info(f"Initialized data pipeline for {len(symbols)} symbols")
        
        # Initialize model ensemble
        self.models = self._initialize_models()
        self.model_names = list(self.models.keys())
        logger.info(f"Initialized {len(self.models)} models: {self.model_names}")
        
        # Initialize Portfolio Manager
        # It will be initialized per symbol in a dict to allow multiple portfolios
        self.portfolio_managers: Dict[str, PortfolioManager] = {
            symbol: PortfolioManager(
                initial_capital=self.settings.initial_capital, 
                transaction_cost=self.settings.transaction_cost, 
            ) for symbol in symbols
        }
        logger.info(f"Initialized portfolio managers for {len(symbols)} symbols")
        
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
        
        # Try to load existing models
        for symbol in symbols:
            loaded = self.load_models(symbol)
            if loaded > 0:
                logger.info(f"Loaded {loaded} pre-trained models for {symbol}")
        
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
                        batch_size: int = 32,
                        start_date: Optional[str] = None,
                        end_date: Optional[str] = None) -> Dict:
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
        data = self.data_pipeline.get_training_data(
            symbol,
            start_date=start_date,
            end_date=end_date,
            validation_split=0.2
        )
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
        
        # Save models after training
        saved_count = self.save_models(symbol)
        logger.info(f"Saved {saved_count}/{len(self.models)} models to disk")
        
        return results
    
    def train_global_models(self,
                            symbols: List[str],
                            epochs: int = 50,
                            batch_size: int = 32,
                            start_date: Optional[str] = None,
                            end_date: Optional[str] = None) -> Dict:
        """
        Train ONE set of models on pooled data from many symbols (global training)
        """
        logger.info(f"{'='*60}")
        logger.info(f"Global training on {len(symbols)} symbols")
        logger.info(f"{'='*60}")
        
        X_train_list, y_train_list = [], []
        X_val_list, y_val_list = [], []
        features_ref = None
        target_col = f'target_return_{self.horizon}'
        
        for sym in symbols:
            data = self.data_pipeline.get_training_data(
                symbol=sym,
                start_date=start_date,
                end_date=end_date,
                validation_split=0.2
            )
            train_df = data['train']
            val_df = data['val']
            if train_df.empty or val_df.empty:
                continue
            # Pick target
            tcol = target_col if target_col in train_df.columns else None
            if tcol is None:
                cand = [c for c in train_df.columns if 'target_return' in c]
                if not cand:
                    continue
                tcol = cand[0]
            # Features (align across symbols)
            feats = self.data_pipeline.get_feature_names(train_df)
            # Clean
            train_df = train_df.replace([np.inf, -np.inf], np.nan).dropna(subset=[tcol])
            val_df = val_df.replace([np.inf, -np.inf], np.nan).dropna(subset=[tcol])
            train_df[feats] = train_df[feats].fillna(0)
            val_df[feats] = val_df[feats].fillna(0)
            X_train_list.append(train_df[feats].values)
            y_train_list.append(train_df[tcol].values)
            X_val_list.append(val_df[feats].values)
            y_val_list.append(val_df[tcol].values)
            if features_ref is None:
                features_ref = feats
        
        if not X_train_list:
            logger.warning("No pooled training data available")
            return {'status': 'failed', 'reason': 'no_data'}
        
        X_train = np.vstack(X_train_list)
        y_train = np.hstack(y_train_list)
        X_val = np.vstack(X_val_list) if X_val_list else X_train[-len(y_train):]
        y_val = np.hstack(y_val_list) if y_val_list else y_train[-len(y_train):]
        
        logger.info(f"Pooled training samples: {X_train.shape[0]}")
        logger.info(f"Pooled validation samples: {X_val.shape[0]}")
        logger.info(f"Features: {X_train.shape[1]}")
        
        results = {}
        for name in ['LSTM', 'GRU', 'Transformer']:
            logger.info(f"\nGlobal training {name}...")
            try:
                history = self.models[name].train(
                    X_train, y_train,
                    epochs=epochs,
                    batch_size=batch_size
                )
                predictions, _ = self.models[name].predict(X_val)
                mask = predictions != 0
                if mask.sum() > 0:
                    from sklearn.metrics import mean_squared_error, mean_absolute_error
                    mse = mean_squared_error(y_val[mask], predictions[mask])
                    mae = mean_absolute_error(y_val[mask], predictions[mask])
                    results[name] = {'status': 'success', 'mse': mse, 'mae': mae, 'valid_predictions': int(mask.sum())}
                    logger.info(f"  ✓ {name} global - MSE: {mse:.6f}, MAE: {mae:.6f}")
                else:
                    results[name] = {'status': 'failed', 'reason': 'no valid predictions'}
            except Exception as e:
                results[name] = {'status': 'failed', 'error': str(e)}
                logger.error(f"  ✗ {name} failed: {e}")
        
        # Save globally
        saved_count = self.save_models('GLOBAL')
        logger.info(f"Saved {saved_count} models under GLOBAL")
        results['status'] = 'success'
        results['scope'] = 'GLOBAL'
        return results
    
    def predict_ensemble(self, 
                        symbol: str,
                        method: str = 'weighted_average',
                        end_date: Optional[str] = None) -> Dict:
        """
        Make ensemble prediction using all models
        
        Args:
            symbol: Stock symbol
            method: Ensemble method ('weighted_average', 'best_model', 'meta_learning')
            
        Returns:
            Dictionary with predictions and metadata
        """
        # Get current data
        df = self.data_pipeline.get_inference_data(symbol, lookback_days=100, end_date=end_date)
        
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
        
        logger.info(f"[DEBUG_ORCH] Attempting individual model predictions for {symbol}...") # DEBUG
        for name, model in self.models.items():
            if not model.is_trained:
                logger.warning(f"{name} not trained for {symbol}")
                continue
            
            try:
                if name in ['LSTM', 'GRU', 'Transformer']:
                    pred, unc = model.predict(X)
                    logger.info(f"[DEBUG_ORCH] {name} raw prediction shape: {pred.shape}, unc shape: {unc.shape}") # DEBUG
                    # Take last valid prediction
                    mask = pred != 0
                    if mask.sum() > 0:
                        predictions[name] = pred[mask][-1]
                        uncertainties[name] = unc[mask][-1]
                        logger.info(f"[DEBUG_ORCH] {name} last valid prediction: {predictions[name]}, uncertainty: {uncertainties[name]}") # DEBUG
                    else:
                        logger.warning(f"[DEBUG_ORCH] {name} produced no valid predictions (all zero)") # DEBUG
                        continue
                        
                elif name == 'Prophet':
                    pred, unc = model.predict(periods=self.horizon)
                    predictions[name] = pred[0]  # Next day
                    uncertainties[name] = unc[0]
                    logger.info(f"[DEBUG_ORCH] {name} prediction: {predictions[name]}, uncertainty: {uncertainties[name]}") # DEBUG
                    
                elif name == 'ARIMA':
                    pred, unc = model.predict(steps=self.horizon)
                    predictions[name] = pred[0]  # Next day
                    uncertainties[name] = unc[0]
                    logger.info(f"[DEBUG_ORCH] {name} prediction: {predictions[name]}, uncertainty: {uncertainties[name]}") # DEBUG
                    
            except Exception as e:
                logger.error(f"Error getting prediction from {name}: {e}")
                continue
        
        if not predictions:
            logger.warning(f"[DEBUG_ORCH] No valid individual predictions available for {symbol}") # DEBUG
            return {'error': 'no_predictions'}
        
        logger.info(f"[DEBUG_ORCH] Aggregating predictions with method: {method}") # DEBUG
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
        
        elif method == 'meta_learning' and self.enable_meta_learning:
            # Build market state for meta-learner
            # Recent errors per model
            recent_errors = {}
            if symbol in self.performance_history:
                for m in self.model_names:
                    errors = self.performance_history[symbol].get(m, [])
                    if errors:
                        recent_errors[m] = float(np.mean(errors[-10:]))
                    else:
                        recent_errors[m] = 0.0
            else:
                recent_errors = {m: 0.0 for m in self.model_names}
            
            # Derive market features from current dataframe
            volatility = 0.0
            volume_trend = 0.0
            regime_label = 1
            sentiment_score = 0.0
            try:
                if 'returns' in df.columns and len(df['returns'].dropna()) > 20:
                    volatility = float(df['returns'].rolling(20).std().iloc[-1])
            except Exception:
                volatility = 0.0
            try:
                if 'volume' in df.columns and len(df['volume'].dropna()) > 5:
                    volume_trend = float(df['volume'].pct_change().rolling(5).mean().iloc[-1])
            except Exception:
                volume_trend = 0.0
            try:
                if 'market_regime' in df.columns:
                    regime_label = int(df['market_regime'].iloc[-1])
                elif 'regime' in df.columns:
                    regime_label = int(df['regime'].iloc[-1])
            except Exception:
                regime_label = 1
            try:
                if 'sentiment_mean' in df.columns:
                    sentiment_score = float(df['sentiment_mean'].fillna(0.0).iloc[-1])
            except Exception:
                sentiment_score = 0.0
            
            market_state = {
                **{f'error_{k}': v for k, v in recent_errors.items()},
                'volatility': float(volatility) if isinstance(volatility, np.ndarray) else volatility,
                'volume_trend': float(volume_trend) if isinstance(volume_trend, np.ndarray) else volume_trend,
                'regime': int(regime_label) if isinstance(regime_label, np.ndarray) else regime_label,
                'sentiment': float(sentiment_score) if isinstance(sentiment_score, np.ndarray) else sentiment_score
            }
            
            # Get adaptive weights from meta-learner for this symbol
            weights_all = self.meta_learners[symbol].get_adaptive_weights(market_state)
            # Keep only models that provided predictions
            weights = {m: float(weights_all.get(m, 0.0)) for m in predictions.keys()}
            total_w = sum(weights.values())
            if total_w == 0:
                # Fallback to equal if meta-learner yields zeros
                weights = {name: 1.0/len(predictions) for name in predictions.keys()}
            else:
                weights = {k: v/total_w for k, v in weights.items()}
            
            final_prediction = sum(predictions[name] * weights.get(name, 0.0) 
                                   for name in predictions.keys())
            final_uncertainty = sum(uncertainties[name] * weights.get(name, 0.0) 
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
        
        # Store last predictions and market state for evaluation updates
        try:
            self.performance_history[symbol]['last_predictions'] = dict(predictions)
            self.performance_history[symbol]['last_uncertainties'] = dict(uncertainties)
            # Save last market state if computed, else build a minimal one
            if 'market_state' not in self.performance_history[symbol]:
                self.performance_history[symbol]['market_state'] = {}
            # Prefer the meta-learning market_state if available
            if 'market_state' in locals():
                self.performance_history[symbol]['last_market_state'] = market_state
            else:
                # Re-compute market state for logging/portfolio if not already done by meta-learning
                volatility = 0.0
                volume_trend = 0.0
                regime_label = 1
                sentiment_score = 0.0
                
                if 'returns' in df.columns and len(df['returns'].dropna()) > 20:
                    volatility = float(df['returns'].rolling(20).std().iloc[-1])
                if 'volume' in df.columns and len(df['volume'].dropna()) > 5:
                    volume_trend = float(df['volume'].pct_change().rolling(5).mean().iloc[-1])
                if 'market_regime' in df.columns:
                    regime_label = int(df['market_regime'].iloc[-1])
                elif 'regime' in df.columns:
                    regime_label = int(df['regime'].iloc[-1])
                if 'sentiment_mean' in df.columns:
                    sentiment_score = float(df['sentiment_mean'].fillna(0.0).iloc[-1])

                market_state = {
                    'volatility': float(volatility) if isinstance(volatility, np.ndarray) else volatility,
                    'volume_trend': float(volume_trend) if isinstance(volume_trend, np.ndarray) else volume_trend,
                    'regime': int(regime_label) if isinstance(regime_label, np.ndarray) else regime_label,
                    'sentiment': float(sentiment_score) if isinstance(sentiment_score, np.ndarray) else sentiment_score
                }
                self.performance_history[symbol]['last_market_state'] = market_state
        except Exception as e:
            logger.error(f"Error saving last market state: {e}")
            market_state = {
                'volatility': 0.0, 'volume_trend': 0.0, 'regime': 1, 'sentiment': 0.0
            } # Default in case of error
        
        return {
            'symbol': symbol,
            'prediction': final_prediction,
            'uncertainty': final_uncertainty,
            'individual_predictions': predictions,
            'individual_uncertainties': uncertainties,
            'weights': weights,
            'method': method,
            'timestamp': datetime.now().isoformat(),
            'market_state': market_state # Include market state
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
        last_market_state = self.performance_history[symbol].get('last_market_state', {})
        
        for model_name, prediction in last_predictions.items():
            error = abs(prediction - actual_value)
            self.performance_history[symbol][model_name].append(error)
            # Update meta-learner with per-model error and market state
            if self.enable_meta_learning and symbol in getattr(self, 'meta_learners', {}):
                try:
                    # Ensure market_state is hashable by converting numpy arrays to floats
                    hashable_market_state = {k: (float(v) if isinstance(v, np.ndarray) else v) for k, v in last_market_state.items()}
                    
                    self.meta_learners[symbol].update_performance(
                        model_name=model_name,
                        error=float(error),
                        market_state=hashable_market_state or {}
                    )
                except Exception as e:
                    logger.error(f"Meta-learning update error for {model_name}: {e}")
        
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
    
    def _aggregate_portfolio_performance_metrics(self, symbols: List[str]) -> Dict:
        """
        Aggregates performance metrics from all individual portfolio managers.
        (Placeholder for now, implementation to follow)
        """
        total_return = 0.0
        total_volatility = 0.0
        total_sharpe_ratio = 0.0
        num_active_portfolios = 0

        for symbol in symbols:
            if symbol in self.portfolio_managers:
                metrics = self.portfolio_managers[symbol].get_portfolio_performance_metrics()
                if metrics:
                    total_return += metrics.get('total_return', 0.0)
                    total_volatility += metrics.get('volatility', 0.0)
                    total_sharpe_ratio += metrics.get('sharpe_ratio', 0.0)
                    num_active_portfolios += 1
        
        if num_active_portfolios > 0:
            return {
                'overall_total_return': total_return / num_active_portfolios,
                'overall_volatility': total_volatility / num_active_portfolios,
                'overall_sharpe_ratio': total_sharpe_ratio / num_active_portfolios,
                'num_active_portfolios': num_active_portfolios
            }
        return {}

    def execute_multi_asset_trades(self, symbols: List[str]) -> Dict:
        """
        Executes trading decisions across multiple assets based on next-day predictions.
        
        Args:
            symbols: A list of symbols to trade.
        
        Returns:
            A dictionary containing overall portfolio performance metrics and individual trade results.
        """
        all_trade_results = []
        total_portfolio_value = 0.0
        
        logger.info(f"[DEBUG_MULTI_TRADE] Starting multi-asset trade execution for {len(symbols)} symbols.") # DEBUG

        for symbol in symbols:
            logger.info(f"[DEBUG_MULTI_TRADE] Processing symbol: {symbol}") # DEBUG
            
            try:
                # 1. Fetch latest data
                # Use get_inference_data to fetch and process latest data
                logger.info(f"[DEBUG_MULTI_TRADE] Inside execute_multi_asset_trades. self.settings: {self.settings}, lookback_days: {getattr(self.settings, 'lookback_days', 'N/A')}") # DEBUG
                df_latest = self.data_pipeline.get_inference_data(symbol, lookback_days=self.settings.lookback_days, end_date=datetime.now().strftime('%Y-%m-%d')) # Changed to self.settings

                if df_latest.empty:
                    logger.warning(f"[DEBUG_MULTI_TRADE] No data for {symbol}, skipping.") # DEBUG
                    continue
                
                current_price = df_latest['close'].iloc[-1]
                logger.info(f"[DEBUG_MULTI_TRADE] Fetched current price for {symbol}: {current_price:.2f}") # DEBUG

                # 2. Get next-day prediction and market state
                prediction_results = self.predict_ensemble(symbol, method='meta_learning', end_date=df_latest['date'].iloc[-1].strftime('%Y-%m-%d'))
                logger.info(f"[DEBUG_MULTI_TRADE] Prediction results for {symbol}: {prediction_results}") # DEBUG
                
                if 'error' in prediction_results:
                    logger.warning(f"[DEBUG_MULTI_TRADE] Prediction error for {symbol}: {prediction_results['error']}, skipping trade.") # DEBUG
                    continue
                    
                next_day_prediction = prediction_results['prediction']
                market_state = prediction_results['market_state']
                uncertainty = prediction_results['uncertainty']
                
                # 3. Make trading decision using PortfolioManager
                if symbol not in self.portfolio_managers:
                    # Use self.settings for initial_capital and transaction_cost
                    self.portfolio_managers[symbol] = PortfolioManager(
                        initial_capital=self.settings.initial_capital, 
                        transaction_cost=self.settings.transaction_cost)
                    
                action_id, target_position, portfolio_summary = self.make_trading_decision(
                    symbol,
                    current_price
                )
                logger.info(f"[DEBUG_MULTI_TRADE] Trade decision for {symbol}: Action ID {action_id}, Target Position {target_position:.2f}") # DEBUG

                trade_info = {
                    'symbol': symbol,
                    'date': df_latest['date'].iloc[-1].strftime('%Y-%m-%d'),
                    'current_price': current_price,
                    'predicted_return': next_day_prediction,
                    'action_id': action_id,
                    'action_str': self.portfolio_managers[symbol].env.ACTION_SPACE[action_id],
                    'target_position': target_position,
                    'portfolio_value_after_trade': portfolio_summary['current_value']
                }
                all_trade_results.append(trade_info)
                logger.info(f"Trade decision for {symbol}: {trade_info['action_str']} (Predicted Return: {next_day_prediction:.4f})")
                
                # Aggregate portfolio value
                total_portfolio_value += portfolio_summary['current_value'] # Summing individual portfolio values
                
            except Exception as e:
                logger.error(f"[DEBUG_MULTI_TRADE] Error during multi-asset trade for {symbol}: {e}") # DEBUG
                
        logger.info(f"[DEBUG_MULTI_TRADE] Multi-asset trade execution complete. Total portfolio value: {total_portfolio_value:.2f}") # DEBUG
        # After processing all symbols, calculate overall performance metrics (this will require more logic in PortfolioManager)
        # For now, we'll return aggregated value and individual trade results.
        return {
            'overall_portfolio_value': total_portfolio_value,
            'all_trade_results': all_trade_results,
            'overall_performance_metrics': self._aggregate_portfolio_performance_metrics(symbols) # New aggregation method
        }

    def save_models(self, symbol: str):
        """Save all trained models to disk"""
        import joblib
        import os
        
        symbol_dir = os.path.join(self.model_save_dir, symbol)
        os.makedirs(symbol_dir, exist_ok=True)
        
        saved_count = 0
        for model_name, model in self.models.items():
            try:
                model_path = os.path.join(symbol_dir, f"{model_name}.joblib")
                joblib.dump(model, model_path)
                logger.info(f"Saved {model_name} to {model_path}")
                saved_count += 1
            except Exception as e:
                logger.error(f"Error saving {model_name}: {e}")
        
        # Save training status
        try:
            status_path = os.path.join(symbol_dir, "training_status.joblib")
            joblib.dump({
                'training_status': self.training_status,
                'performance_history': dict(self.performance_history)
            }, status_path)
            logger.info(f"Saved training status for {symbol}")
        except Exception as e:
            logger.error(f"Error saving training status: {e}")
        
        return saved_count
    
    def load_models(self, symbol: str) -> int:
        """Load existing models from disk"""
        import joblib
        import os
        
        symbol_dir = os.path.join(self.model_save_dir, symbol)
        if not os.path.exists(symbol_dir):
            logger.info(f"No saved models found for {symbol}")
            return 0
        
        loaded_count = 0
        
        # Load training status
        status_path = os.path.join(symbol_dir, "training_status.joblib")
        if os.path.exists(status_path):
            try:
                data = joblib.load(status_path)
                self.training_status.update(data.get('training_status', {}))
                for k, v in data.get('performance_history', {}).items():
                    self.performance_history[k].update(v)
                logger.info(f"Loaded training status for {symbol}")
            except Exception as e:
                logger.error(f"Error loading training status: {e}")
        
        # Load models
        for model_name in self.model_names:
            model_path = os.path.join(symbol_dir, f"{model_name}.joblib")
            if os.path.exists(model_path):
                try:
                    self.models[model_name] = joblib.load(model_path)
                    logger.info(f"Loaded {model_name} from {model_path}")
                    loaded_count += 1
                except Exception as e:
                    logger.error(f"Error loading {model_name}: {e}")
        
        return loaded_count

    def make_trading_decision(self, symbol: str, current_price: float) -> Tuple[int, float, Dict]:
        """
        Make a trading decision for a given symbol using the PortfolioManager.

        Args:
            symbol: The stock symbol.
            current_price: The current price of the asset.

        Returns:
            Tuple of (action_id, target_position, portfolio_summary).
        """
        if symbol not in self.portfolio_managers:
            logger.error(f"Portfolio manager not initialized for {symbol}")
            return 2, 0.0, {}

        portfolio_manager = self.portfolio_managers[symbol]

        # Get latest predictions and market state
        ensemble_result = self.predict_ensemble(symbol, method='meta_learning')
        if 'error' in ensemble_result:
            logger.error(f"Could not get ensemble prediction for {symbol}: {ensemble_result['error']}")
            return 2, 0.0, portfolio_manager.get_portfolio_summary() # Default to hold
        
        prediction = ensemble_result['prediction']
        uncertainty = ensemble_result['uncertainty']
        market_state = ensemble_result.get('market_state', {'volatility': 0.0, 'regime': 1})
        volatility = market_state.get('volatility', 0.0)
        regime = market_state.get('regime', 1)

        # Get current portfolio state
        portfolio_summary = portfolio_manager.get_portfolio_summary()
        current_portfolio_value = portfolio_summary.get('current_value', portfolio_manager.initial_capital)
        current_position = portfolio_summary.get('current_position', 0.0)

        # Get action from RL agent
        action_id, target_position = portfolio_manager.get_action(
            portfolio_value=current_portfolio_value,
            position=current_position,
            prediction=prediction,
            uncertainty=uncertainty,
            volatility=volatility,
            regime=regime
        )

        # Update the trading environment to reflect the action and new price
        # This needs to be done carefully to simulate real-time steps
        # For now, we will just record the target position and assume a step occurs later
        portfolio_manager.env.position = target_position
        portfolio_manager.env.portfolio_value = current_portfolio_value # Keep consistent until step

        logger.info(f"Trading decision for {symbol}: Action ID {action_id}, Target Position {target_position:.2f}")

        return action_id, target_position, portfolio_manager.get_portfolio_summary()

    def get_portfolio_performance(self, symbol: str) -> Dict:
        """
        Retrieve portfolio performance metrics for a given symbol.
        """
        if symbol not in self.portfolio_managers:
            return {}
        return self.portfolio_managers[symbol].get_portfolio_performance_metrics()

    def get_portfolio_history(self, symbol: str) -> List[Dict]:
        """
        Retrieve portfolio value history for a given symbol.
        """
        if symbol not in self.portfolio_managers:
            return []
        return self.portfolio_managers[symbol].get_portfolio_history()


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
        enable_meta_learning=True,
        settings_obj=settings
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

