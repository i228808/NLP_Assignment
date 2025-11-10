"""
Adaptive Training System
Implements continuous learning, model specialization, and regime-based training
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
import logging
from datetime import datetime, timedelta
from collections import deque
import torch
from torch.utils.data import DataLoader, TensorDataset

from services.data_pipeline import DataPipeline
from models.lstm_model import LSTMForecaster
from models.gru_model import GRUForecaster
from models.transformer_model import TransformerForecaster
from models.prophet_model import ProphetForecaster
from models.arima_garch_model import ARIMAGARCHForecaster
from services.true_adaptive_learning import IncrementalLearner, ContinualLearningOrchestrator
from services.evaluation import ContinuousEvaluator # New import

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelSpecialization:
    """
    Defines how each model should be specialized
    
    Key Insight: Different models for different tasks!
    - LSTM: Short-term (1-5 days) intraday patterns
    - Transformer: Short-term with attention to recent events
    - GRU: Mid-term (1-2 weeks) trend following
    - Prophet: Long-term (1-3 months) seasonality
    - ARIMA: Long-term volatility modeling
    """
    
    SPECIALIZATIONS = {
        'LSTM': {
            'horizon': 1,  # 1-day predictions
            'lookback': 10,  # Use 10 days of history
            'regime': 'volatile',  # Best in volatile markets
            'features': ['price', 'volume', 'technical'],
            'update_frequency': 'daily',  # Update every day
            'epochs': 100,
            'description': 'Specialist for short-term volatile markets'
        },
        'Transformer': {
            'horizon': 1,  # 1-day predictions
            'lookback': 20,  # Use 20 days for attention
            'regime': 'trending',  # Best in trending markets
            'features': ['price', 'technical', 'sentiment'],
            'update_frequency': 'daily',
            'epochs': 80,
            'description': 'Specialist for trending markets with sentiment'
        },
        'GRU': {
            'horizon': 5,  # 5-day predictions
            'lookback': 30,  # Use 30 days
            'regime': 'stable',  # Best in stable markets
            'features': ['price', 'volume', 'technical'],
            'update_frequency': 'weekly',  # Update weekly
            'epochs': 120,
            'description': 'Specialist for mid-term stable trends'
        },
        'Prophet': {
            'horizon': 20,  # 20-day predictions
            'lookback': 180,  # Use 6 months
            'regime': 'all',  # Works in all regimes
            'features': ['price', 'holidays', 'seasonality'],
            'update_frequency': 'monthly',  # Update monthly
            'epochs': 50,
            'description': 'Specialist for long-term seasonality'
        },
        'ARIMA': {
            'horizon': 10,  # 10-day predictions
            'lookback': 90,  # Use 3 months
            'regime': 'volatile',  # Best for volatility
            'features': ['returns', 'volatility'],
            'update_frequency': 'weekly',
            'epochs': 30,
            'description': 'Specialist for volatility forecasting'
        }
    }


class ContinuousLearningEngine:
    """
    Implements continuous/adaptive learning for all models
    
    Key Features:
    1. Online Learning: Update models with new data incrementally
    2. Experience Replay: Maintain buffer of recent data
    3. Drift-Triggered Retraining: Retrain when performance degrades
    4. Regime-Based Updates: Train models based on current market regime
    """
    
    def __init__(self, 
                 symbols: List[str],
                 data_pipeline: DataPipeline):
        self.symbols = symbols
        self.data_pipeline = data_pipeline
        
        # Experience replay buffers (store recent data)
        self.experience_buffers = {
            symbol: deque(maxlen=1000) for symbol in symbols
        }
        
        # Model update schedules
        self.last_training = {
            model: datetime.now() - timedelta(days=999)
            for model in ModelSpecialization.SPECIALIZATIONS.keys()
        }
        
        # Performance tracking for adaptive retraining
        self.performance_windows = {
            model: deque(maxlen=50) for model in ModelSpecialization.SPECIALIZATIONS.keys()
        }
        
        # Continuous Evaluators for each model-symbol pair
        self.evaluators: Dict[Tuple[str, str], ContinuousEvaluator] = {}
        for symbol in self.symbols:
            for model_name in ModelSpecialization.SPECIALIZATIONS.keys():
                self.evaluators[(symbol, model_name)] = ContinuousEvaluator()

        # Initialize specialized models
        self.models = self._initialize_specialized_models()
        self.orchestrator = ContinualLearningOrchestrator(
            {name: learner.model for name, learner in self.models.items() if isinstance(learner, IncrementalLearner)}
        )
        
        logger.info("ContinuousLearningEngine initialized")
        logger.info("=" * 70)
        logger.info("MODEL SPECIALIZATIONS:")
        for model_name, spec in ModelSpecialization.SPECIALIZATIONS.items():
            logger.info(f"\n{model_name}:")
            logger.info(f"  Purpose: {spec['description']}")
            logger.info(f"  Horizon: {spec['horizon']} days")
            logger.info(f"  Lookback: {spec['lookback']} days")
            logger.info(f"  Best Regime: {spec['regime']}")
            logger.info(f"  Training Epochs: {spec['epochs']}")
            logger.info(f"  Update Frequency: {spec['update_frequency']}")
        logger.info("=" * 70)
    
    def _initialize_specialized_models(self) -> Dict:
        """Initialize models with specialized configurations"""
        models = {}
        
        for model_name, spec in ModelSpecialization.SPECIALIZATIONS.items():
            if model_name == 'LSTM':
                model_instance = LSTMForecaster(
                    horizon=spec['horizon'],
                    sequence_length=spec['lookback'],
                    hidden_size=128,  # Larger for better accuracy
                    num_layers=3,
                    dropout=0.2
                )
                models[model_name] = IncrementalLearner(model_instance, use_ewc=True)
            elif model_name == 'GRU':
                model_instance = GRUForecaster(
                    horizon=spec['horizon'],
                    sequence_length=spec['lookback'],
                    hidden_size=128,
                    num_layers=3,
                    dropout=0.2
                )
                models[model_name] = IncrementalLearner(model_instance, use_ewc=True)
            elif model_name == 'Transformer':
                model_instance = TransformerForecaster(
                    horizon=spec['horizon'],
                    sequence_length=spec['lookback'],
                    d_model=128,
                    nhead=8,
                    num_layers=4,
                    dropout=0.2
                )
                models[model_name] = IncrementalLearner(model_instance, use_ewc=True)
            elif model_name == 'Prophet':
                models[model_name] = ProphetForecaster(
                    horizon=spec['horizon']
                )
            elif model_name == 'ARIMA':
                models[model_name] = ARIMAGARCHForecaster(
                    horizon=spec['horizon'],
                    arima_order=(2, 1, 2)  # More complex for volatility
                )
        
        return models
    
    def should_retrain(self, model_name: str, force: bool = False) -> bool:
        """
        Determine if a model should be retrained
        
        Triggers:
        1. Scheduled update (daily/weekly/monthly)
        2. Performance degradation
        3. Force flag (manual trigger)
        """
        if force:
            return True
        
        spec = ModelSpecialization.SPECIALIZATIONS[model_name]
        last_train = self.last_training[model_name]
        now = datetime.now()
        
        # Check schedule
        if spec['update_frequency'] == 'daily':
            should_update = (now - last_train).days >= 1
        elif spec['update_frequency'] == 'weekly':
            should_update = (now - last_train).days >= 7
        elif spec['update_frequency'] == 'monthly':
            should_update = (now - last_train).days >= 30
        else:
            should_update = False
        
        # Check performance degradation
        recent_errors = list(self.performance_windows[model_name])
        if len(recent_errors) >= 10:
            recent_avg = np.mean(recent_errors[-5:])
            historical_avg = np.mean(recent_errors[:5])
            
            # If recent performance is 20% worse, retrain
            if recent_avg > historical_avg * 1.2:
                logger.warning(f"{model_name} performance degraded! Triggering retrain.")
                return True
        
        return should_update
    
    def train_specialized_model(self,
                               model_name: str,
                               symbol: str,
                               regime: Optional[str] = None) -> Dict:
        """
        Train a model with its specialized configuration
        
        Args:
            model_name: Model to train
            symbol: Stock symbol
            regime: Current market regime (optional)
        """
        logger.info(f"\n{'='*70}")
        logger.info(f"SPECIALIZED TRAINING: {model_name} for {symbol}")
        logger.info(f"{'='*70}")
        
        spec = ModelSpecialization.SPECIALIZATIONS[model_name]
        model = self.models[model_name]
        
        logger.info(f"Specialization: {spec['description']}")
        logger.info(f"Horizon: {spec['horizon']} days")
        logger.info(f"Training epochs: {spec['epochs']}")
        
        # Get specialized data
        if model_name in ['LSTM', 'GRU', 'Transformer']:
            # Deep learning models: Use technical features
            data = self.data_pipeline.get_training_data(
                symbol, 
                validation_split=0.2
            )
            
            train_df = data['train']
            val_df = data['val']
            
            # Get target for specific horizon
            target_col = f'target_return_{spec["horizon"]}'
            
            if target_col not in train_df.columns:
                logger.warning(f"Target {target_col} not found, using default")
                target_col = [c for c in train_df.columns if 'target_return' in c][0]
            
            # Clean data
            features = self.data_pipeline.get_feature_names(train_df)
            train_df = train_df.replace([np.inf, -np.inf], np.nan).dropna(subset=[target_col])
            val_df = val_df.replace([np.inf, -np.inf], np.nan).dropna(subset=[target_col])
            
            train_df[features] = train_df[features].fillna(0)
            val_df[features] = val_df[features].fillna(0)
            
            # Filter by regime if specified
            if regime and regime != 'all' and 'market_regime' in train_df.columns:
                regime_map = {'volatile': 0, 'trending': 1, 'stable': 2}
                if regime in regime_map:
                    regime_label = regime_map[regime]
                    train_df = train_df[train_df['market_regime'] == regime_label]
                    val_df = val_df[val_df['market_regime'] == regime_label]
                    logger.info(f"Filtered to regime: {regime} (label {regime_label})")
            
            X_train = train_df[features].values
            y_train = train_df[target_col].values
            X_val = val_df[features].values
            y_val = val_df[target_col].values
            
            logger.info(f"Training samples: {len(X_train)}")
            logger.info(f"Validation samples: {len(X_val)}")
            logger.info(f"Features: {len(features)}")
            
            # Train with specialized epochs
            history = model.train(
                X_train, y_train,
                epochs=spec['epochs'],
                batch_size=32,
                learning_rate=0.0001  # Lower LR for better convergence
            )
            
            # Evaluate
            predictions, _ = model.predict(X_val)
            mask = predictions != 0
            
            if mask.sum() > 0:
                from sklearn.metrics import mean_squared_error, mean_absolute_error
                mse = mean_squared_error(y_val[mask], predictions[mask])
                mae = mean_absolute_error(y_val[mask], predictions[mask])
                
                # Store performance in ContinuousEvaluator
                evaluator = self.evaluators[(symbol, model_name)]
                for pred, act in zip(predictions[mask], y_val[mask]):
                    evaluator.evaluate_prediction(pred, act)

                # Store performance for adaptive retraining
                self.performance_windows[model_name].append(mae)
                
                result = {
                    'status': 'success',
                    'mse': mse,
                    'mae': mae,
                    'epochs': spec['epochs'],
                    'samples': len(X_train),
                    'specialization': spec['description']
                }
                
                logger.info(f"✓ Training complete!")
                logger.info(f"  MSE: {mse:.6f}")
                logger.info(f"  MAE: {mae:.6f}")
            else:
                result = {'status': 'failed', 'reason': 'no valid predictions'}
        
        elif model_name == 'Prophet':
            # Prophet: Use long-term data
            data = self.data_pipeline.get_training_data(symbol)
            train_df = data['train']
            
            target_col = f'target_return_{spec["horizon"]}'
            if target_col not in train_df.columns:
                target_col = [c for c in train_df.columns if 'target_return' in c][0]
            
            prophet_df = train_df[['date', target_col]].copy()
            prophet_df = prophet_df.rename(columns={'date': 'ds', target_col: 'y'})
            
            if hasattr(prophet_df['ds'].dtype, 'tz') and prophet_df['ds'].dt.tz is not None:
                prophet_df['ds'] = prophet_df['ds'].dt.tz_localize(None)
            
            result = model.train(prophet_df)
            logger.info(f"✓ Prophet trained on {len(prophet_df)} days")
        
        elif model_name == 'ARIMA':
            # ARIMA: Use returns data
            data = self.data_pipeline.get_training_data(symbol)
            train_df = data['train']
            
            returns = train_df['returns'].dropna().values
            result = model.train(returns)
            logger.info(f"✓ ARIMA trained on {len(returns)} returns")
        
        # Update last training time
        self.last_training[model_name] = datetime.now()
        
        return result
    
    def online_update(self, 
                     model_name: str,
                     symbol: str,
                     new_data: pd.DataFrame):
        """
        Incrementally update a model with new data (online learning)
        
        This is TRUE continuous learning!
        """
        logger.info(f"\n📡 ONLINE UPDATE: {model_name} for {symbol}")
        logger.info(f"New data points: {len(new_data)}")
        
        spec = ModelSpecialization.SPECIALIZATIONS[model_name]
        
        # For deep learning models, use the IncrementalLearner
        if model_name in ['LSTM', 'GRU', 'Transformer']:
            learner = self.models[model_name]
            
            # Prepare new_data for IncrementalLearner
            features = self.data_pipeline.get_feature_names(new_data)
            target_col = f'target_return_{spec["horizon"]}'
            
            if target_col not in new_data.columns:
                logger.warning(f"Target {target_col} not found in new_data for {model_name}")
                return {'status': 'skipped', 'reason': 'no_target_in_new_data'}

            new_data_cleaned = new_data.replace([np.inf, -np.inf], np.nan).dropna(subset=[target_col])
            if len(new_data_cleaned) == 0:
                logger.warning(f"No valid data after cleaning for {model_name}")
                return {'status': 'skipped', 'reason': 'no_valid_data_after_cleaning'}
            
            X_new = torch.tensor(new_data_cleaned[features].values, dtype=torch.float32)
            y_new = torch.tensor(new_data_cleaned[target_col].values, dtype=torch.float32).unsqueeze(1)
            
            new_dataset = TensorDataset(X_new, y_new)
            new_data_loader = DataLoader(new_dataset, batch_size=16, shuffle=False)
            
            result = learner.incremental_update(new_data_loader)
            learner.consolidate_knowledge(new_data_loader) # Consolidate knowledge after update
            
            # Evaluate online update performance using ContinuousEvaluator
            evaluator = self.evaluators[(symbol, model_name)]
            # Make predictions on the new data to evaluate
            model_instance = learner.model # Get the underlying model from the learner
            if hasattr(model_instance, 'predict'):
                # Assuming X_new has the correct shape for prediction
                online_predictions, _ = model_instance.predict(X_new.cpu().numpy()) 
                online_actuals = y_new.cpu().numpy().flatten()

                for pred, act in zip(online_predictions, online_actuals):
                    evaluator.evaluate_prediction(pred, act)

            return result
        
        # Fallback for other models or if IncrementalLearner is not used
        # Add to experience buffer
        for _, row in new_data.iterrows():
            self.experience_buffers[symbol].append(row.to_dict())
        
        model = self.models[model_name]
        
        # For deep learning models: fine-tune on recent data
        if model_name in ['LSTM', 'GRU', 'Transformer'] and model.is_trained:
            # Get recent data from buffer
            recent_data = list(self.experience_buffers[symbol])[-100:]
            if len(recent_data) < 50:
                logger.info("Not enough data for online update yet")
                return {'status': 'skipped', 'reason': 'insufficient_data'}
            
            # Convert to dataframe
            recent_df = pd.DataFrame(recent_data)
            
            # Prepare features
            features = self.data_pipeline.get_feature_names(recent_df)
            target_col = f'target_return_{spec["horizon"]}'
            
            if target_col not in recent_df.columns:
                logger.warning(f"Target {target_col} not found in buffer")
                return {'status': 'skipped', 'reason': 'no_target'}
            
            recent_df = recent_df.replace([np.inf, -np.inf], np.nan).dropna(subset=[target_col])
            if len(recent_df) < 10:
                return {'status': 'skipped', 'reason': 'too_few_valid'}
            
            recent_df[features] = recent_df[features].fillna(0)
            
            X_new = recent_df[features].values
            y_new = recent_df[target_col].values
            
            # Fine-tune with low learning rate (incremental update)
            logger.info(f"Fine-tuning on {len(X_new)} recent samples...")
            model.train(
                X_new, y_new,
                epochs=5,  # Few epochs for fine-tuning
                batch_size=16,
                learning_rate=0.00001  # Very low LR for stability
            )
            
            logger.info("✓ Online update complete")
            return {'status': 'success', 'samples_updated': len(X_new)}
        
        return {'status': 'skipped', 'reason': 'not_applicable'}
    
    def get_best_model_for_regime(self, regime: str) -> str:
        """
        Select best model based on current market regime
        
        This enables regime-aware model switching!
        """
        regime_specialists = {
            'volatile': 'LSTM',
            'trending': 'Transformer',
            'stable': 'GRU',
            'unknown': 'Prophet'
        }
        
        return regime_specialists.get(regime, 'Prophet')
    
    def adaptive_ensemble_weights(self, symbol: str) -> Dict[str, float]:
        """
        Calculate adaptive ensemble weights based on recent performance
        
        This is dynamic weighting based on what's working NOW!
        """
        weights = {}
        
        for model_name in self.models.keys():
            recent_errors = list(self.performance_windows[model_name])
            
            if len(recent_errors) == 0:
                # No history: equal weight
                weights[model_name] = 1.0
            else:
                # Weight inversely to recent error
                recent_mae = np.mean(recent_errors[-10:])
                weights[model_name] = 1.0 / (1.0 + recent_mae)
        
        # Normalize
        total = sum(weights.values())
        if total > 0:
            weights = {k: v/total for k, v in weights.items()}
        
        return weights


if __name__ == "__main__":
    from services.data_pipeline import DataPipeline
    
    print("="*70)
    print("ADAPTIVE TRAINING SYSTEM - DEMONSTRATION")
    print("="*70)
    
    # Initialize
    symbols = ['AAPL']
    data_pipeline = DataPipeline(symbols)
    engine = ContinuousLearningEngine(symbols, data_pipeline)
    
    # Train specialized models
    print("\n" + "="*70)
    print("TRAINING SPECIALIZED MODELS")
    print("="*70)
    
    for model_name in ['LSTM', 'Transformer', 'GRU']:
        print(f"\nTraining {model_name}...")
        result = engine.train_specialized_model(model_name, 'AAPL')
        
        if result.get('status') == 'success':
            print(f"✓ {model_name}: MAE = {result['mae']:.6f}")
            print(f"  Specialization: {result['specialization']}")
        else:
            print(f"✗ {model_name}: {result.get('reason', 'unknown')}")
    
    print("\n" + "="*70)
    print("ADAPTIVE WEIGHTS DEMONSTRATION")
    print("="*70)
    
    weights = engine.adaptive_ensemble_weights('AAPL')
    print("\nCurrent model weights based on performance:")
    for model, weight in sorted(weights.items(), key=lambda x: x[1], reverse=True):
        print(f"  {model}: {weight:.3f} ({weight*100:.1f}%)")

