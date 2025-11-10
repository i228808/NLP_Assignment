"""
Main Orchestration Script
Adaptive FinTech Forecasting System
"""
import argparse
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import logging
from typing import Dict, List
import warnings
warnings.filterwarnings('ignore')

from config import settings
from services.data_ingestion import DataIngestionService
from services.feature_engineering import FeatureEngineeringService
from services.drift_detection import ComprehensiveDriftDetectionSystem
from services.meta_learning import MetaLearningOrchestrator, EnsembleAggregator
from services.portfolio_manager import RLPortfolioManager
from services.evaluation import ContinuousEvaluator, ModelComparison

from models.lstm_model import LSTMForecaster
from models.transformer_model import TransformerForecaster
from models.gru_model import GRUForecaster
from models.prophet_model import ProphetForecaster
from models.arima_garch_model import SimpleARIMAForecaster

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class AdaptiveForecaster:
    """
    Main forecasting system orchestrator
    """
    
    def __init__(self, symbols: List[str] = None):
        """
        Initialize adaptive forecaster
        
        Args:
            symbols: List of stock symbols to forecast
        """
        if symbols is None:
            symbols = settings.yahoo_finance_symbols
        
        self.symbols = symbols
        
        # Services
        self.data_service = DataIngestionService(symbols)
        self.feature_service = FeatureEngineeringService()
        self.drift_detector = ComprehensiveDriftDetectionSystem()
        
        # Models
        self.models = {}
        self.initialize_models()
        
        # Meta-learning
        model_names = list(self.models.keys())
        self.meta_orchestrator = MetaLearningOrchestrator(model_names)
        self.ensemble_aggregator = EnsembleAggregator(aggregation_method='weighted_average')
        
        # Portfolio manager
        self.portfolio_manager = RLPortfolioManager(
            initial_capital=settings.initial_capital,
            transaction_cost=settings.transaction_cost,
            max_position=settings.max_position_size
        )
        
        # Evaluation
        self.evaluator = ContinuousEvaluator()
        self.model_comparison = ModelComparison()
        
        # Data storage
        self.training_data = {}
        self.predictions_history = {}
        
    def initialize_models(self):
        """Initialize all forecasting models"""
        
        logger.info("Initializing forecasting models...")
        
        # Short-term models
        self.models['LSTM'] = LSTMForecaster(
            horizon=5,
            sequence_length=20,
            hidden_size=settings.hidden_size,
            num_layers=settings.num_layers,
            dropout=settings.dropout,
            learning_rate=settings.learning_rate
        )
        
        self.models['Transformer'] = TransformerForecaster(
            horizon=5,
            sequence_length=20,
            d_model=settings.hidden_size,
            learning_rate=settings.learning_rate * 0.5
        )
        
        # Mid-term models
        self.models['GRU'] = GRUForecaster(
            horizon=10,
            sequence_length=30,
            hidden_size=settings.hidden_size,
            num_layers=settings.num_layers,
            dropout=settings.dropout,
            learning_rate=settings.learning_rate
        )
        
        # Long-term models
        self.models['Prophet'] = ProphetForecaster(horizon=30)
        self.models['ARIMA'] = SimpleARIMAForecaster(horizon=30)
        
        logger.info(f"Initialized {len(self.models)} models: {list(self.models.keys())}")
    
    def fetch_and_prepare_data(self, symbol: str, days: int = 365) -> pd.DataFrame:
        """
        Fetch and prepare data for a symbol
        
        Args:
            symbol: Stock symbol
            days: Days of historical data
            
        Returns:
            Prepared DataFrame
        """
        logger.info(f"Fetching data for {symbol}...")
        
        # Calculate date range
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days)
        
        # Fetch data
        df = self.data_service.get_complete_dataset(
            symbol,
            start_date=start_date.strftime('%Y-%m-%d'),
            end_date=end_date.strftime('%Y-%m-%d')
        )
        
        if df.empty:
            logger.error(f"No data retrieved for {symbol}")
            return pd.DataFrame()
        
        # Feature engineering
        df = self.feature_service.engineer_features(df, include_targets=True)
        
        logger.info(f"Prepared {len(df)} samples for {symbol}")
        
        return df
    
    def train(self, symbol: str = None, days: int = 365):
        """
        Train all models
        
        Args:
            symbol: Symbol to train on (if None, train on first symbol)
            days: Days of historical data
        """
        if symbol is None:
            symbol = self.symbols[0]
        
        logger.info(f"Starting training for {symbol}...")
        
        # Fetch and prepare data
        df = self.fetch_and_prepare_data(symbol, days)
        
        if df.empty:
            logger.error("Cannot train: no data available")
            return
        
        # Store training data
        self.training_data[symbol] = df
        
        # Prepare features and targets
        feature_names = self.feature_service.get_feature_names(df)
        X = df[feature_names].values
        y = df['close'].values
        dates = pd.to_datetime(df['date'])
        
        # Split train/test
        train_size = int(len(X) * 0.8)
        X_train, X_test = X[:train_size], X[train_size:]
        y_train, y_test = y[:train_size], y[train_size:]
        
        logger.info(f"Training set: {len(X_train)} samples, Test set: {len(X_test)} samples")
        
        # Train each model
        for model_name, model in self.models.items():
            try:
                logger.info(f"Training {model_name}...")
                
                # Special handling for Prophet (needs dates)
                if model_name == 'Prophet':
                    model.train(X_train, y_train, dates=dates[:train_size])
                else:
                    # Reduce epochs for faster training
                    epochs = min(settings.epochs, 50)
                    model.train(X_train, y_train, epochs=epochs, batch_size=settings.batch_size)
                
                # Evaluate
                metrics = model.evaluate(X_test, y_test)
                logger.info(f"{model_name} - MAE: {metrics['mae']:.4f}, "
                          f"RMSE: {metrics['rmse']:.4f}, MAPE: {metrics['mape']:.2f}%")
                
            except Exception as e:
                logger.error(f"Error training {model_name}: {e}")
        
        logger.info("Training complete!")
        
        # Train RL portfolio manager
        self._train_portfolio_manager(symbol)
    
    def _train_portfolio_manager(self, symbol: str):
        """Train RL portfolio manager"""
        
        logger.info("Training RL portfolio manager...")
        
        df = self.training_data.get(symbol)
        if df is None or df.empty:
            logger.warning("No data for portfolio training")
            return
        
        try:
            # Prepare data for RL training
            prices = df['close'].values
            
            # Get ensemble predictions
            predictions, _ = self.predict_with_ensemble(symbol)
            if len(predictions) != len(prices):
                predictions = np.full_like(prices, prices.mean())
            
            confidence = np.ones(len(prices)) * 0.7
            
            # Prepare features
            feature_names = self.feature_service.get_feature_names(df)
            features = df[feature_names].values
            
            # Ensure arrays have same length
            min_len = min(len(prices), len(predictions), len(features))
            prices = prices[:min_len]
            predictions = predictions[:min_len]
            confidence = confidence[:min_len]
            features = features[:min_len]
            
            # Train with reduced timesteps for faster execution
            self.portfolio_manager.train(
                prices=prices,
                predictions=predictions,
                confidence=confidence,
                features=features,
                timesteps=min(settings.rl_timesteps, 5000)
            )
            
            logger.info("RL portfolio manager training complete")
            
        except Exception as e:
            logger.error(f"Error training portfolio manager: {e}")
    
    def predict_with_ensemble(self, symbol: str) -> tuple:
        """
        Make predictions using ensemble
        
        Args:
            symbol: Symbol to predict
            
        Returns:
            Tuple of (predictions, uncertainties)
        """
        df = self.training_data.get(symbol)
        if df is None or df.empty:
            logger.warning(f"No training data for {symbol}")
            return np.array([]), np.array([])
        
        # Prepare features
        feature_names = self.feature_service.get_feature_names(df)
        X = df[feature_names].values
        
        # Get market state for meta-learning
        last_row = df.iloc[-1]
        market_state = {
            'volatility': last_row.get('volatility_20', 0.02),
            'volume_trend': last_row.get('volume_ratio', 1.0),
            'regime': int(last_row.get('regime', 1)),
            'sentiment': last_row.get('sentiment_mean', 0.0)
        }
        
        # Get adaptive weights from meta-orchestrator
        weights = self.meta_orchestrator.select_models(market_state)
        
        # Get predictions from all models
        predictions_dict = {}
        uncertainties_dict = {}
        
        for model_name, model in self.models.items():
            if model.is_trained:
                try:
                    pred, unc = model.predict(X)
                    predictions_dict[model_name] = pred
                    uncertainties_dict[model_name] = unc
                except Exception as e:
                    logger.error(f"Error predicting with {model_name}: {e}")
        
        if not predictions_dict:
            logger.warning("No trained models available for prediction")
            return np.array([]), np.array([])
        
        # Aggregate predictions
        ensemble_pred, ensemble_unc = self.ensemble_aggregator.aggregate(
            predictions_dict,
            uncertainties_dict,
            weights
        )
        
        return ensemble_pred, ensemble_unc
    
    def predict(self, symbol: str = None, horizon: int = None) -> Dict:
        """
        Make predictions
        
        Args:
            symbol: Symbol to predict
            horizon: Prediction horizon
            
        Returns:
            Dictionary with predictions and metadata
        """
        if symbol is None:
            symbol = self.symbols[0]
        
        if horizon is None:
            horizon = settings.prediction_horizon
        
        logger.info(f"Generating predictions for {symbol}...")
        
        # Get ensemble predictions
        predictions, uncertainties = self.predict_with_ensemble(symbol)
        
        if len(predictions) == 0:
            logger.error("No predictions generated")
            return {}
        
        # Get last N predictions
        predictions = predictions[-horizon:]
        uncertainties = uncertainties[-horizon:]
        
        # Get current price
        df = self.training_data.get(symbol)
        if df is not None and not df.empty:
            current_price = df['close'].iloc[-1]
        else:
            current_price = predictions[0] if len(predictions) > 0 else 0
        
        result = {
            'symbol': symbol,
            'current_price': current_price,
            'predictions': predictions.tolist(),
            'uncertainties': uncertainties.tolist(),
            'horizon': horizon,
            'timestamp': datetime.now().isoformat()
        }
        
        logger.info(f"Predictions: {predictions[:3]}...")
        
        return result
    
    def run_backtest(self, symbol: str = None):
        """
        Run backtest
        
        Args:
            symbol: Symbol to backtest
        """
        if symbol is None:
            symbol = self.symbols[0]
        
        logger.info(f"Running backtest for {symbol}...")
        
        df = self.training_data.get(symbol)
        if df is None or df.empty:
            logger.error("No data for backtest")
            return
        
        # Get data for backtest
        prices = df['close'].values
        predictions, _ = self.predict_with_ensemble(symbol)
        
        if len(predictions) != len(prices):
            predictions = np.full_like(prices, prices.mean())
        
        confidence = np.ones(len(prices)) * 0.7
        
        feature_names = self.feature_service.get_feature_names(df)
        features = df[feature_names].values
        
        # Ensure same length
        min_len = min(len(prices), len(predictions), len(features))
        prices = prices[:min_len]
        predictions = predictions[:min_len]
        confidence = confidence[:min_len]
        features = features[:min_len]
        
        # Run backtest
        results = self.portfolio_manager.backtest(
            prices=prices,
            predictions=predictions,
            confidence=confidence,
            features=features
        )
        
        # Display results
        logger.info("=" * 60)
        logger.info("BACKTEST RESULTS")
        logger.info("=" * 60)
        logger.info(f"Final Portfolio Value: ${results.get('final_portfolio_value', 0):.2f}")
        logger.info(f"Total Return: {results.get('total_return', 0):.2f}%")
        logger.info(f"Sharpe Ratio: {results.get('sharpe_ratio', 0):.2f}")
        logger.info(f"Max Drawdown: {results.get('max_drawdown', 0):.2f}%")
        logger.info(f"Number of Trades: {results.get('num_trades', 0)}")
        logger.info("=" * 60)
        
        return results
    
    def save_models(self, directory: str = "models/artifacts"):
        """Save all models"""
        import os
        os.makedirs(directory, exist_ok=True)
        
        for model_name, model in self.models.items():
            if model.is_trained:
                path = os.path.join(directory, f"{model_name}.pkl")
                model.save(path)
                logger.info(f"Saved {model_name} to {path}")
    
    def load_models(self, directory: str = "models/artifacts"):
        """Load all models"""
        import os
        
        for model_name, model in self.models.items():
            path = os.path.join(directory, f"{model_name}.pkl")
            if os.path.exists(path):
                model.load(path)
                logger.info(f"Loaded {model_name} from {path}")


def main():
    """Main entry point"""
    
    parser = argparse.ArgumentParser(description="Adaptive FinTech Forecasting System")
    parser.add_argument('--symbols', type=str, help='Comma-separated list of symbols')
    parser.add_argument('--mode', type=str, default='train', 
                       choices=['train', 'predict', 'backtest', 'all'],
                       help='Operation mode')
    parser.add_argument('--days', type=int, default=365, help='Days of historical data')
    parser.add_argument('--horizon', type=int, default=5, help='Prediction horizon')
    
    args = parser.parse_args()
    
    # Parse symbols
    if args.symbols:
        symbols = [s.strip() for s in args.symbols.split(',')]
    else:
        symbols = settings.yahoo_finance_symbols[:3]  # Use first 3 symbols
    
    logger.info("=" * 60)
    logger.info("ADAPTIVE FINTECH FORECASTING SYSTEM")
    logger.info("=" * 60)
    logger.info(f"Symbols: {symbols}")
    logger.info(f"Mode: {args.mode}")
    logger.info("=" * 60)
    
    # Initialize forecaster
    forecaster = AdaptiveForecaster(symbols)
    
    # Run based on mode
    if args.mode == 'train' or args.mode == 'all':
        for symbol in symbols:
            forecaster.train(symbol, days=args.days)
        
        # Save models
        forecaster.save_models()
    
    if args.mode == 'predict' or args.mode == 'all':
        for symbol in symbols:
            result = forecaster.predict(symbol, horizon=args.horizon)
            if result:
                print(f"\nPredictions for {symbol}:")
                print(f"Current Price: ${result['current_price']:.2f}")
                print(f"Next {args.horizon} predictions: {result['predictions']}")
    
    if args.mode == 'backtest' or args.mode == 'all':
        for symbol in symbols:
            forecaster.run_backtest(symbol)
    
    logger.info("\nDone!")
    logger.info("\nTo launch the dashboard, run: streamlit run dashboard.py")


if __name__ == "__main__":
    main()

