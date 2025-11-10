"""
Main Orchestration Script
Adaptive FinTech Forecasting System
"""
import utils.session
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
from services.portfolio_manager import PortfolioManager
from services.evaluation import ContinuousEvaluator, ModelComparison
from services.model_orchestrator import ModelOrchestrator # New import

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
        
        # Portfolio manager (handled by ModelOrchestrator now)
        # self.portfolio_manager = PortfolioManager(
        #     initial_capital=settings.initial_capital,
        #     transaction_cost=settings.transaction_cost,
        #     max_position=settings.max_position_size
        # )
        
        # Initialize the main ModelOrchestrator
        self.orchestrator = ModelOrchestrator(
            symbols=self.symbols,
            settings_obj=settings, # Correctly placed
            horizon=settings.prediction_horizon,
            enable_drift_detection=True,
            enable_meta_learning=True,
            model_save_dir="saved_models" # Explicitly pass the default value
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
        # Models are now initialized within the ModelOrchestrator
        # This method can be removed or repurposed if needed.
        pass # Remove model initialization here
    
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
        self._train_portfolio_manager(symbol, df) # Pass df here
    
    def _train_portfolio_manager(self, symbol: str, df: pd.DataFrame):
        """
        Train RL portfolio manager using the ModelOrchestrator's portfolio manager.
        
        Args:
            symbol: Symbol to train on
            df: DataFrame containing historical data including prices, predictions, etc.
        """
        logger.info("Training RL portfolio manager via ModelOrchestrator...")
        
        if df.empty:
            logger.warning("No data for portfolio training")
            return
        
        try:
            prices = df['close'].values
            timestamps = pd.to_datetime(df['date']).tolist() # Get timestamps
            
            # For training the portfolio manager, we need historical predictions
            # We can use a simplified approach for demonstration or generate them if available
            # For now, let's assume simple predictions for RL training
            predictions_for_rl = np.zeros_like(prices)
            uncertainties_for_rl = np.zeros_like(prices)
            volatilities_for_rl = np.zeros_like(prices)
            regimes_for_rl = np.ones_like(prices, dtype=int)

            # Populate with actual predictions if available from a backtest or previous run
            # For a proper backtest, this data should come from the historical model predictions
            # For simplicity, using dummy data now.

            # You could potentially call orchestrator.predict_ensemble in a loop for historical data
            # This would be part of a more elaborate backtesting strategy within the orchestrator

            # Need to ensure the lengths match for all inputs
            min_len = min(len(prices), len(timestamps), len(predictions_for_rl), 
                          len(uncertainties_for_rl), len(volatilities_for_rl), len(regimes_for_rl))
            
            prices = prices[:min_len]
            timestamps = timestamps[:min_len]
            predictions_for_rl = predictions_for_rl[:min_len]
            uncertainties_for_rl = uncertainties_for_rl[:min_len]
            volatilities_for_rl = volatilities_for_rl[:min_len]
            regimes_for_rl = regimes_for_rl[:min_len]

            self.orchestrator.portfolio_managers[symbol].train(
                prices=prices,
                predictions=predictions_for_rl,
                uncertainties=uncertainties_for_rl,
                volatilities=volatilities_for_rl,
                regimes=regimes_for_rl,
                timestamps=timestamps,
                total_timesteps=min(settings.rl_timesteps, 5000)
            )
            logger.info(f"RL portfolio manager for {symbol} training complete")
        except Exception as e:
            logger.error(f"Error training portfolio manager for {symbol}: {e}")
    
    def predict_with_ensemble(self, symbol: str) -> tuple:
        """
        Make predictions using ensemble via ModelOrchestrator
        """
        # This method now just wraps the orchestrator's method
        ensemble_result = self.orchestrator.predict_ensemble(symbol, method='meta_learning')
        if 'error' in ensemble_result:
            return np.array([]), np.array([])
        return np.array([ensemble_result['prediction']]), np.array([ensemble_result['uncertainty']])

    def predict(self, symbol: str = None, horizon: int = None) -> Dict:
        """
        Make predictions using ModelOrchestrator and get a trading decision.
        """
        if symbol is None:
            symbol = self.symbols[0]
        
        if horizon is None:
            horizon = settings.prediction_horizon
        
        logger.info(f"Generating predictions and trading decision for {symbol}...")
        
        # Get latest data for current price
        df_latest = self.data_service.get_complete_dataset(
            symbol,
            start_date=(datetime.now() - timedelta(days=7)).strftime('%Y-%m-%d'),
            end_date=datetime.now().strftime('%Y-%m-%d')
        )
        current_price = df_latest['close'].iloc[-1] if not df_latest.empty else 0.0

        action_id, target_position, portfolio_summary = self.orchestrator.make_trading_decision(symbol, current_price)
        
        # Get portfolio performance and history
        portfolio_performance = self.orchestrator.get_portfolio_performance(symbol)
        portfolio_history = self.orchestrator.get_portfolio_history(symbol)

        # Get ensemble prediction for display
        ensemble_result = self.orchestrator.predict_ensemble(symbol, method='meta_learning')
        prediction = ensemble_result.get('prediction', 0.0)
        uncertainty = ensemble_result.get('uncertainty', 0.0)

        result = {
            'symbol': symbol,
            'current_price': current_price,
            'prediction': prediction,
            'uncertainty': uncertainty,
            'trading_action_id': action_id,
            'target_position': target_position,
            'portfolio_summary': portfolio_summary,
            'portfolio_performance': portfolio_performance,
            'portfolio_history': portfolio_history,
            'timestamp': datetime.now().isoformat()
        }
        
        logger.info(f"Prediction for {symbol}: {prediction:.2f}, Action: {action_id}")
        logger.info(f"Current Portfolio Value: {portfolio_summary.get('current_value', 0.0):.2f}")
        
        return result
    
    def trade_multiple_assets(self, symbols: List[str]) -> Dict:
        """
        Initiates multi-asset trading via the ModelOrchestrator.
        
        Args:
            symbols: List of stock symbols to trade.
        
        Returns:
            Dictionary containing overall portfolio performance and individual trade results.
        """
        logger.info(f"Initiating multi-asset trading for symbols: {symbols}...")
        return self.orchestrator.execute_multi_asset_trades(symbols)

    def run_backtest(self, symbol: str = None):
        """
        Run backtest using the ModelOrchestrator's portfolio manager.
        """
        if symbol is None:
            symbol = self.symbols[0]
        
        logger.info(f"Running backtest for {symbol} via ModelOrchestrator...")
        
        df = self.training_data.get(symbol)
        if df is None or df.empty:
            logger.error("No data for backtest")
            return
        
        # Get data for backtest
        prices = df['close'].values
        timestamps = pd.to_datetime(df['date']).tolist()

        # Instead of calling predict_with_ensemble directly on AdaptiveForecaster
        # we should ideally use a backtesting loop that calls ModelOrchestrator.predict_ensemble
        # and ModelOrchestrator.make_trading_decision sequentially for each historical step.
        # For simplicity, let's mock predictions for now, or use a pre-generated set if available.

        # Dummy predictions for backtest. In a real scenario, this would come from historical model predictions.
        predictions = np.zeros_like(prices)
        uncertainties = np.zeros_like(prices)
        volatilities = np.zeros_like(prices)
        regimes = np.ones_like(prices, dtype=int)

        # Train the portfolio manager with historical data for backtesting
        self.orchestrator.portfolio_managers[symbol].train(
            prices=prices,
            predictions=predictions,
            uncertainties=uncertainties,
            volatilities=volatilities,
            regimes=regimes,
            timestamps=timestamps,
            total_timesteps=min(settings.rl_timesteps, 5000) # Re-train for backtest scenario
        )

        # Run backtest simulation using the trained portfolio manager
        results = self.orchestrator.portfolio_managers[symbol].evaluate(
            prices=prices,
            predictions=predictions,
            uncertainties=uncertainties,
            volatilities=volatilities,
            regimes=regimes,
            timestamps=timestamps
        )
        
        # Display results
        logger.info("=" * 60)
        logger.info(f"BACKTEST RESULTS for {symbol}")
        logger.info("=" * 60)
        logger.info(f"Final Portfolio Value: ${results.get('final_portfolio_value', 0):.2f}")
        logger.info(f"Total Return: {results.get('total_return', 0):.2f}%")
        
        # Get detailed performance metrics from the portfolio manager after evaluation
        perf_metrics = self.orchestrator.get_portfolio_performance(symbol)
        for metric, value in perf_metrics.items():
            logger.info(f"  {metric.replace('_', ' ').title()}: {value:.2f}")

        logger.info(f"Number of Trades: {results.get('num_trades', 0)}")
        logger.info("=" * 60)
        
        return results
    
    def save_models(self, directory: str = "models/artifacts"):
        """
        Save all models via ModelOrchestrator
        """
        for symbol in self.symbols:
            self.orchestrator.save_models(symbol)
        logger.info(f"All models and orchestrator state saved for symbols: {self.symbols}")

    def load_models(self, directory: str = "models/artifacts"):
        """
        Load all models via ModelOrchestrator
        """
        for symbol in self.symbols:
            self.orchestrator.load_models(symbol)
        logger.info(f"All models and orchestrator state loaded for symbols: {self.symbols}")


def main():
    """Main entry point"""
    
    parser = argparse.ArgumentParser(description="Adaptive FinTech Forecasting System")
    parser.add_argument('--symbols', type=str, help='Comma-separated list of symbols')
    parser.add_argument('--mode', type=str, default='train', 
                       choices=['train', 'predict', 'backtest', 'all', 'trade_multiple_assets'],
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
                print(f"Next prediction: {result['prediction']:.2f} (±{result['uncertainty']:.2f})")
                print(f"Trading Action: {['Strong Sell', 'Sell', 'Hold', 'Buy', 'Strong Buy'][result['trading_action_id']]}")
                print(f"Target Position: {result['target_position']:.2f}")
                print(f"Portfolio Value: ${result['portfolio_summary'].get('current_value', 0.0):.2f}")
                print(f"Total Return: {result['portfolio_performance'].get('total_return', 0.0):.2f}%")

    if args.mode == 'trade_multiple_assets': # Added new mode for multi-asset trading
        logger.info("\nExecuting multi-asset trades...")
        trade_results = forecaster.trade_multiple_assets(symbols)
        logger.info(f"Overall Portfolio Value: {trade_results.get('overall_portfolio_value', 0.0):.2f}")
        logger.info(f"Overall Total Return: {trade_results.get('overall_performance_metrics', {}).get('overall_total_return', 0.0):.2f}%")

    if args.mode == 'backtest' or args.mode == 'all':
        for symbol in symbols:
            forecaster.run_backtest(symbol)
    
    logger.info("\nDone!")
    logger.info("\nTo launch the dashboard, run: streamlit run dashboard.py")


if __name__ == "__main__":
    main() # Call main function

