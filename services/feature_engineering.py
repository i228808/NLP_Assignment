"""
Feature Engineering Service
Creates technical indicators and detects market regimes
"""
import pandas as pd
import numpy as np
from typing import Dict, List
import logging
from ta import add_all_ta_features
from ta.volatility import BollingerBands, AverageTrueRange
from ta.trend import MACD, EMAIndicator, SMAIndicator
from ta.momentum import RSIIndicator, StochasticOscillator
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FeatureEngineeringService:
    """Service for creating features from raw market data"""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.regime_model = None
    
    def add_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add comprehensive technical indicators to DataFrame
        
        Args:
            df: DataFrame with OHLCV data
            
        Returns:
            DataFrame with added technical indicators
        """
        if df.empty or len(df) < 20:
            logger.warning("Insufficient data for technical indicators")
            return df
        
        df = df.copy()
        
        try:
            # Price-based features
            df['returns'] = df['close'].pct_change()
            df['log_returns'] = np.log(df['close'] / df['close'].shift(1))
            
            # Moving Averages
            df['sma_5'] = SMAIndicator(close=df['close'], window=5).sma_indicator()
            df['sma_10'] = SMAIndicator(close=df['close'], window=10).sma_indicator()
            df['sma_20'] = SMAIndicator(close=df['close'], window=20).sma_indicator()
            df['sma_50'] = SMAIndicator(close=df['close'], window=min(50, len(df)//2)).sma_indicator()
            
            df['ema_12'] = EMAIndicator(close=df['close'], window=12).ema_indicator()
            df['ema_26'] = EMAIndicator(close=df['close'], window=26).ema_indicator()
            
            # RSI
            df['rsi'] = RSIIndicator(close=df['close'], window=14).rsi()
            
            # MACD
            macd = MACD(close=df['close'])
            df['macd'] = macd.macd()
            df['macd_signal'] = macd.macd_signal()
            df['macd_diff'] = macd.macd_diff()
            
            # Bollinger Bands
            bb = BollingerBands(close=df['close'], window=20, window_dev=2)
            df['bb_high'] = bb.bollinger_hband()
            df['bb_low'] = bb.bollinger_lband()
            df['bb_mid'] = bb.bollinger_mavg()
            df['bb_width'] = (df['bb_high'] - df['bb_low']) / df['bb_mid']
            df['bb_position'] = (df['close'] - df['bb_low']) / (df['bb_high'] - df['bb_low'])
            
            # ATR (Average True Range)
            df['atr'] = AverageTrueRange(high=df['high'], low=df['low'], close=df['close']).average_true_range()
            
            # Stochastic Oscillator
            stoch = StochasticOscillator(high=df['high'], low=df['low'], close=df['close'])
            df['stoch_k'] = stoch.stoch()
            df['stoch_d'] = stoch.stoch_signal()
            
            # Volume indicators
            df['volume_sma'] = df['volume'].rolling(window=20).mean()
            df['volume_ratio'] = df['volume'] / df['volume_sma']
            
            # Price momentum
            df['momentum_5'] = df['close'] / df['close'].shift(5) - 1
            df['momentum_10'] = df['close'] / df['close'].shift(10) - 1
            df['momentum_20'] = df['close'] / df['close'].shift(20) - 1
            
            # Volatility
            df['volatility_20'] = df['returns'].rolling(window=20).std()
            df['volatility_50'] = df['returns'].rolling(window=min(50, len(df)//2)).std()
            
            # High-Low spread
            df['hl_spread'] = (df['high'] - df['low']) / df['close']
            
            # Price position in day's range
            df['price_position'] = (df['close'] - df['low']) / (df['high'] - df['low'])
            df['price_position'] = df['price_position'].fillna(0.5)
            
            logger.info(f"Added {len([c for c in df.columns if c not in ['open', 'high', 'low', 'close', 'volume', 'date', 'symbol']])} technical indicators")
            
        except Exception as e:
            logger.error(f"Error adding technical indicators: {e}")
        
        return df
    
    def add_lagged_features(self, df: pd.DataFrame, lags: List[int] = [1, 2, 3, 5, 7]) -> pd.DataFrame:
        """
        Add lagged features for time series
        
        Args:
            df: DataFrame with features
            lags: List of lag periods
            
        Returns:
            DataFrame with lagged features
        """
        df = df.copy()
        
        key_features = ['close', 'volume', 'returns', 'volatility_20', 'rsi']
        
        for feature in key_features:
            if feature in df.columns:
                for lag in lags:
                    df[f'{feature}_lag_{lag}'] = df[feature].shift(lag)
        
        return df
    
    def add_rolling_statistics(self, df: pd.DataFrame, windows: List[int] = [5, 10, 20]) -> pd.DataFrame:
        """
        Add rolling statistics
        
        Args:
            df: DataFrame with features
            windows: List of rolling window sizes
            
        Returns:
            DataFrame with rolling statistics
        """
        df = df.copy()
        
        for window in windows:
            if len(df) >= window:
                df[f'close_rolling_mean_{window}'] = df['close'].rolling(window=window).mean()
                df[f'close_rolling_std_{window}'] = df['close'].rolling(window=window).std()
                df[f'volume_rolling_mean_{window}'] = df['volume'].rolling(window=window).mean()
        
        return df
    
    def detect_market_regime(self, df: pd.DataFrame, n_regimes: int = 3) -> pd.DataFrame:
        """
        Detect market regimes using clustering
        
        Regimes:
        0 - Stable/Low Volatility
        1 - Trending/Medium Volatility
        2 - Volatile/High Volatility
        
        Args:
            df: DataFrame with features
            n_regimes: Number of regimes to detect
            
        Returns:
            DataFrame with regime labels
        """
        if df.empty or len(df) < 50:
            df['regime'] = 1
            return df
        
        df = df.copy()
        
        # Features for regime detection
        regime_features = []
        feature_names = ['returns', 'volatility_20', 'volume_ratio', 'atr']
        
        for feat in feature_names:
            if feat in df.columns:
                regime_features.append(feat)
        
        if not regime_features:
            df['regime'] = 1
            return df
        
        # Prepare data
        X = df[regime_features].copy()
        X = X.ffill().bfill().fillna(0)
        
        # Standardize
        X_scaled = self.scaler.fit_transform(X)
        
        # Cluster
        if self.regime_model is None:
            self.regime_model = KMeans(n_clusters=n_regimes, random_state=42, n_init=10)
        
        df['regime'] = self.regime_model.fit_predict(X_scaled)
        
        # Map regimes to interpretable labels based on volatility
        regime_volatility = df.groupby('regime')['volatility_20'].mean()
        # Sort regimes by volatility (low to high)
        sorted_regimes = regime_volatility.sort_values().index
        regime_mapping = {old: new for new, old in enumerate(sorted_regimes)}
        df['regime'] = df['regime'].map(regime_mapping)
        
        logger.info(f"Detected market regimes: {df['regime'].value_counts().to_dict()}")
        
        return df
    
    def create_target_variables(self, df: pd.DataFrame, horizons: List[int] = [1, 5, 10]) -> pd.DataFrame:
        """
        Create target variables for different prediction horizons
        
        Args:
            df: DataFrame with features
            horizons: List of prediction horizons
            
        Returns:
            DataFrame with target variables
        """
        df = df.copy()
        
        for horizon in horizons:
            # Future price
            df[f'target_price_{horizon}'] = df['close'].shift(-horizon)
            
            # Future return
            df[f'target_return_{horizon}'] = df['close'].pct_change(horizon).shift(-horizon)
            
            # Direction (binary: up=1, down=0)
            df[f'target_direction_{horizon}'] = (df[f'target_return_{horizon}'] > 0).astype(int)
        
        return df
    
    def engineer_features(self, df: pd.DataFrame, include_targets: bool = True) -> pd.DataFrame:
        """
        Complete feature engineering pipeline
        
        Args:
            df: Raw DataFrame with OHLCV data
            include_targets: Whether to create target variables
            
        Returns:
            DataFrame with all engineered features
        """
        logger.info(f"Starting feature engineering for {len(df)} rows")
        
        # Add technical indicators
        df = self.add_technical_indicators(df)
        
        # Add lagged features
        df = self.add_lagged_features(df)
        
        # Add rolling statistics
        df = self.add_rolling_statistics(df)
        
        # Detect market regime
        df = self.detect_market_regime(df)
        
        # Create targets
        if include_targets:
            df = self.create_target_variables(df)
        
        # Drop NaN rows
        initial_len = len(df)
        df = df.dropna(subset=['returns', 'rsi', 'macd'])
        logger.info(f"Dropped {initial_len - len(df)} rows with NaN values")
        
        logger.info(f"Feature engineering complete. Final shape: {df.shape}")
        
        return df
    
    def get_feature_names(self, df: pd.DataFrame, exclude_cols: List[str] = None) -> List[str]:
        """
        Get list of feature names, excluding metadata and target columns
        
        Args:
            df: DataFrame
            exclude_cols: Additional columns to exclude
            
        Returns:
            List of feature names
        """
        if exclude_cols is None:
            exclude_cols = []
        
        exclude = ['date', 'symbol', 'open', 'high', 'low', 'close', 'volume'] + exclude_cols
        exclude += [col for col in df.columns if col.startswith('target_')]
        
        features = [col for col in df.columns if col not in exclude]
        
        return features


class MarketRegimeAnalyzer:
    """Analyzer for market regime characteristics"""
    
    @staticmethod
    def analyze_regime_characteristics(df: pd.DataFrame) -> Dict:
        """
        Analyze characteristics of each market regime
        
        Args:
            df: DataFrame with regime labels
            
        Returns:
            Dictionary with regime characteristics
        """
        if 'regime' not in df.columns:
            return {}
        
        characteristics = {}
        
        for regime in df['regime'].unique():
            regime_data = df[df['regime'] == regime]
            
            characteristics[int(regime)] = {
                'count': len(regime_data),
                'avg_return': regime_data['returns'].mean() if 'returns' in regime_data.columns else 0,
                'avg_volatility': regime_data['volatility_20'].mean() if 'volatility_20' in regime_data.columns else 0,
                'avg_volume': regime_data['volume'].mean() if 'volume' in regime_data.columns else 0,
                'label': MarketRegimeAnalyzer._get_regime_label(regime_data)
            }
        
        return characteristics
    
    @staticmethod
    def _get_regime_label(regime_data: pd.DataFrame) -> str:
        """Get descriptive label for regime"""
        if 'volatility_20' not in regime_data.columns:
            return "Unknown"
        
        vol = regime_data['volatility_20'].mean()
        
        if vol < 0.01:
            return "Stable"
        elif vol < 0.02:
            return "Trending"
        else:
            return "Volatile"

