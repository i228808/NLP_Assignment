"""
Complete Data Pipeline Service
Integrates data ingestion + feature engineering into one seamless flow
"""
import pandas as pd
import numpy as np
import logging
from typing import List, Dict, Optional
from services.data_ingestion import DataIngestionService
from services.feature_engineering import FeatureEngineeringService, MarketRegimeAnalyzer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataPipeline:
    """
    Complete data pipeline: Data Ingestion → Feature Engineering → Ready for ML
    
    This pipeline:
    1. Fetches market data from Yahoo Finance
    2. Fetches news sentiment from Google News
    3. Merges market + sentiment data
    4. Adds comprehensive technical indicators
    5. Creates lag and rolling features
    6. Detects market regimes
    7. Creates target variables for ML
    8. Returns clean, feature-rich dataset ready for modeling
    """
    
    def __init__(self, symbols: List[str]):
        """
        Initialize the complete data pipeline
        
        Args:
            symbols: List of stock/crypto ticker symbols
        """
        self.symbols = symbols
        self.data_service = DataIngestionService(symbols)
        self.feature_service = FeatureEngineeringService()
        self.regime_analyzer = MarketRegimeAnalyzer()
        
        logger.info(f"DataPipeline initialized for {len(symbols)} symbols: {symbols}")
    
    def get_processed_data(self, 
                           symbol: str,
                           start_date: Optional[str] = None,
                           end_date: Optional[str] = None,
                           include_sentiment: bool = True,
                           include_targets: bool = True,
                           n_regimes: int = 3,
                           target_horizons: List[int] = [1, 5, 10]) -> pd.DataFrame:
        """
        Get fully processed data for a single symbol
        
        Args:
            symbol: Stock ticker symbol
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
            include_sentiment: Whether to include news sentiment
            include_targets: Whether to create target variables
            n_regimes: Number of market regimes to detect
            target_horizons: Prediction horizons for targets
            
        Returns:
            DataFrame with complete features ready for ML
        """
        logger.info(f"Processing data for {symbol}...")
        
        # Step 1: Get raw market data
        if include_sentiment:
            df = self.data_service.get_complete_dataset(symbol, start_date, end_date)
        else:
            df = self.data_service.fetch_market_data(symbol, start_date, end_date)
        
        if df.empty:
            logger.warning(f"No data available for {symbol}")
            return pd.DataFrame()
        
        logger.info(f"  ✓ Fetched {len(df)} rows of raw data")
        
        # Step 2: Add technical indicators
        df = self.feature_service.add_technical_indicators(df)
        logger.info(f"  ✓ Added technical indicators")
        
        # Step 3: Add lagged features
        df = self.feature_service.add_lagged_features(df, lags=[1, 2, 3, 5, 7])
        logger.info(f"  ✓ Added lag features")
        
        # Step 4: Add rolling statistics
        df = self.feature_service.add_rolling_statistics(df, windows=[5, 10, 20])
        logger.info(f"  ✓ Added rolling features")
        
        # Step 5: Detect market regimes
        df = self.feature_service.detect_market_regime(df, n_regimes=n_regimes)
        logger.info(f"  ✓ Detected {n_regimes} market regimes")
        
        # Step 6: Create target variables (for training)
        if include_targets:
            df = self.feature_service.create_target_variables(df, horizons=target_horizons)
            logger.info(f"  ✓ Created target variables for horizons: {target_horizons}")
        
        # Step 7: Clean data
        original_len = len(df)
        # Drop rows with NaN in critical features
        df = df.dropna(subset=['returns', 'rsi', 'macd'])
        dropped = original_len - len(df)
        
        if dropped > 0:
            logger.info(f"  ✓ Dropped {dropped} rows with missing values")
        
        logger.info(f"✓ Processing complete: {len(df)} rows, {len(df.columns)} features")
        
        return df
    
    def get_batch_processed_data(self,
                                  symbols: Optional[List[str]] = None,
                                  start_date: Optional[str] = None,
                                  end_date: Optional[str] = None,
                                  include_sentiment: bool = True,
                                  include_targets: bool = True) -> Dict[str, pd.DataFrame]:
        """
        Process data for multiple symbols
        
        Args:
            symbols: List of symbols (None = all symbols)
            start_date: Start date
            end_date: End date
            include_sentiment: Whether to include sentiment
            include_targets: Whether to create targets
            
        Returns:
            Dictionary mapping symbol -> DataFrame
        """
        if symbols is None:
            symbols = self.symbols
        
        logger.info(f"Processing batch data for {len(symbols)} symbols...")
        
        results = {}
        for symbol in symbols:
            try:
                df = self.get_processed_data(
                    symbol=symbol,
                    start_date=start_date,
                    end_date=end_date,
                    include_sentiment=include_sentiment,
                    include_targets=include_targets
                )
                
                if not df.empty:
                    results[symbol] = df
                    logger.info(f"  ✓ {symbol}: {len(df)} rows")
                else:
                    logger.warning(f"  ✗ {symbol}: No data")
                    
            except Exception as e:
                logger.error(f"  ✗ {symbol}: Error - {e}")
        
        logger.info(f"Batch processing complete: {len(results)}/{len(symbols)} successful")
        return results
    
    def get_inference_data(self, 
                          symbol: str,
                          lookback_days: int = 250,
                          end_date: Optional[str] = None) -> pd.DataFrame:
        """
        Get data prepared for inference (prediction) - no targets
        
        Args:
            symbol: Stock ticker symbol
            lookback_days: Number of historical days to fetch
            end_date: Optional end date cutoff for inference window
            
        Returns:
            DataFrame ready for prediction
        """
        from datetime import datetime, timedelta
        
        if end_date is None:
            end_dt = datetime.now()
        else:
            end_dt = pd.to_datetime(end_date)
        start_dt = end_dt - timedelta(days=lookback_days)
        
        return self.get_processed_data(
            symbol=symbol,
            start_date=start_dt.strftime('%Y-%m-%d'),
            end_date=end_dt.strftime('%Y-%m-%d'),
            include_sentiment=True,
            include_targets=False  # No targets for inference
        )
    
    def get_training_data(self,
                         symbol: str,
                         start_date: Optional[str] = None,
                         end_date: Optional[str] = None,
                         validation_split: float = 0.2) -> Dict[str, pd.DataFrame]:
        """
        Get data split into training and validation sets
        
        Args:
            symbol: Stock ticker symbol
            start_date: Start date
            end_date: End date
            validation_split: Fraction for validation (0.2 = 20%)
            
        Returns:
            Dictionary with 'train' and 'val' DataFrames
        """
        df = self.get_processed_data(
            symbol=symbol,
            start_date=start_date,
            end_date=end_date,
            include_sentiment=True,
            include_targets=True
        )
        
        if df.empty:
            return {'train': pd.DataFrame(), 'val': pd.DataFrame()}
        
        # Time-series split (no shuffling!)
        split_idx = int(len(df) * (1 - validation_split))
        
        train_df = df.iloc[:split_idx].copy()
        val_df = df.iloc[split_idx:].copy()
        
        logger.info(f"Split data: Train={len(train_df)} rows, Val={len(val_df)} rows")
        
        return {
            'train': train_df,
            'val': val_df
        }
    
    def get_feature_names(self, df: pd.DataFrame) -> List[str]:
        """
        Get list of feature column names (excluding metadata and targets)
        
        Args:
            df: DataFrame
            
        Returns:
            List of feature names
        """
        return self.feature_service.get_feature_names(df)
    
    def analyze_data_quality(self, df: pd.DataFrame) -> Dict:
        """
        Analyze data quality metrics
        
        Args:
            df: DataFrame to analyze
            
        Returns:
            Dictionary with quality metrics
        """
        if df.empty:
            return {}
        
        metrics = {
            'total_rows': len(df),
            'total_columns': len(df.columns),
            'date_range': {
                'start': df['date'].min() if 'date' in df.columns else None,
                'end': df['date'].max() if 'date' in df.columns else None,
            },
            'missing_values': {
                'total': df.isnull().sum().sum(),
                'percentage': (df.isnull().sum().sum() / (len(df) * len(df.columns))) * 100
            },
            'duplicate_rows': df.duplicated().sum(),
        }
        
        # Numeric columns statistics
        numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns
        if len(numeric_cols) > 0:
            metrics['numeric_features'] = {
                'count': len(numeric_cols),
                'with_inf': np.isinf(df[numeric_cols]).sum().sum(),
                'constant_features': len([col for col in numeric_cols if df[col].std() == 0])
            }
        
        # Regime distribution if available
        if 'regime' in df.columns:
            metrics['regime_distribution'] = df['regime'].value_counts().to_dict()
        
        return metrics
    
    def get_regime_analysis(self, df: pd.DataFrame) -> Dict:
        """
        Get detailed market regime analysis
        
        Args:
            df: DataFrame with regime labels
            
        Returns:
            Dictionary with regime characteristics
        """
        return self.regime_analyzer.analyze_regime_characteristics(df)
    
    def export_for_ml(self, 
                      symbol: str,
                      output_path: str,
                      include_validation: bool = True) -> None:
        """
        Export processed data to files for ML training
        
        Args:
            symbol: Stock ticker symbol
            output_path: Base output path (will create train.csv, val.csv)
            include_validation: Whether to create validation split
        """
        import os
        
        if include_validation:
            data = self.get_training_data(symbol)
            
            train_file = os.path.join(output_path, f'{symbol}_train.csv')
            val_file = os.path.join(output_path, f'{symbol}_val.csv')
            
            data['train'].to_csv(train_file, index=False)
            data['val'].to_csv(val_file, index=False)
            
            logger.info(f"Exported training data:")
            logger.info(f"  Train: {train_file}")
            logger.info(f"  Val: {val_file}")
        else:
            df = self.get_processed_data(symbol, include_targets=True)
            
            output_file = os.path.join(output_path, f'{symbol}_data.csv')
            df.to_csv(output_file, index=False)
            
            logger.info(f"Exported data: {output_file}")


class StreamingDataPipeline:
    """Pipeline for real-time streaming data"""
    
    def __init__(self, symbols: List[str]):
        self.symbols = symbols
        self.data_service = DataIngestionService(symbols)
        self.feature_service = FeatureEngineeringService()
        self.historical_data = {}
        
        logger.info("StreamingDataPipeline initialized")
    
    def initialize_history(self, lookback_days: int = 100):
        """
        Load historical data for feature calculation
        
        Args:
            lookback_days: Days of history to load
        """
        from datetime import datetime, timedelta
        
        end_date = datetime.now()
        start_date = end_date - timedelta(days=lookback_days)
        
        for symbol in self.symbols:
            df = self.data_service.fetch_market_data(
                symbol,
                start_date=start_date.strftime('%Y-%m-%d'),
                end_date=end_date.strftime('%Y-%m-%d')
            )
            
            if not df.empty:
                self.historical_data[symbol] = df
                logger.info(f"Loaded {len(df)} rows of history for {symbol}")
    
    def process_new_datapoint(self, symbol: str, new_data: Dict) -> pd.DataFrame:
        """
        Process a new real-time datapoint
        
        Args:
            symbol: Stock ticker
            new_data: Dict with {date, open, high, low, close, volume}
            
        Returns:
            DataFrame with features for the new datapoint
        """
        if symbol not in self.historical_data:
            logger.warning(f"No history for {symbol}, initializing...")
            self.initialize_history()
        
        # Append new data
        new_row = pd.DataFrame([new_data])
        df = pd.concat([self.historical_data[symbol], new_row], ignore_index=True)
        
        # Apply feature engineering
        df = self.feature_service.add_technical_indicators(df)
        df = self.feature_service.add_lagged_features(df, lags=[1, 5])
        df = self.feature_service.detect_market_regime(df)
        
        # Update history (keep last 100 rows)
        self.historical_data[symbol] = df.tail(100)
        
        # Return only the latest row with features
        return df.tail(1)


if __name__ == "__main__":
    # Example usage
    print("="*70)
    print("Testing Data Pipeline")
    print("="*70)
    
    # Initialize pipeline
    pipeline = DataPipeline(['AAPL'])
    
    # Get processed data
    df = pipeline.get_processed_data('AAPL', include_sentiment=False)
    
    print(f"\nProcessed data shape: {df.shape}")
    print(f"Features: {len(pipeline.get_feature_names(df))}")
    print(f"\nSample data:")
    print(df[['date', 'close', 'returns', 'rsi', 'regime']].tail())
    
    # Quality analysis
    quality = pipeline.analyze_data_quality(df)
    print(f"\nData quality:")
    print(f"  Total rows: {quality['total_rows']}")
    print(f"  Total features: {quality['total_columns']}")
    print(f"  Missing values: {quality['missing_values']['total']}")

