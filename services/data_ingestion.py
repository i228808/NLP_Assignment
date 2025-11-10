"""
Data Ingestion Service
Fetches data from Yahoo Finance and Google News
"""
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import List, Dict, Optional
import logging
from GoogleNews import GoogleNews

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataIngestionService:
    """Service for ingesting financial data and news"""
    
    def __init__(self, symbols: List[str]):
        self.symbols = symbols
        self.google_news = GoogleNews(lang='en', region='US')
        
    def fetch_market_data(self, 
                         symbol: str, 
                         start_date: Optional[str] = None,
                         end_date: Optional[str] = None,
                         interval: str = '1d') -> pd.DataFrame:
        """
        Fetch OHLCV data from Yahoo Finance
        
        Args:
            symbol: Stock ticker symbol
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
            interval: Data interval (1d, 1h, etc.)
            
        Returns:
            DataFrame with OHLCV data
        """
        try:
            ticker = yf.Ticker(symbol)
            
            if start_date and end_date:
                df = ticker.history(start=start_date, end=end_date, interval=interval)
            else:
                # Default to last year of data
                df = ticker.history(period='1y', interval=interval)
            
            if df.empty:
                logger.warning(f"No data retrieved for {symbol}")
                return pd.DataFrame()
            
            # Clean column names
            df.columns = [col.lower() for col in df.columns]
            
            # Add symbol column
            df['symbol'] = symbol
            
            # Reset index to make date a column
            df.reset_index(inplace=True)
            # Handle both 'Date' and 'index' as possible column names
            if 'Date' in df.columns:
                df.rename(columns={'Date': 'date'}, inplace=True)
            elif 'index' in df.columns:
                df.rename(columns={'index': 'date'}, inplace=True)
            # If date is already lowercase, keep it
            elif 'date' not in df.columns:
                # Fallback: use the first column as date
                df.rename(columns={df.columns[0]: 'date'}, inplace=True)
            
            logger.info(f"Fetched {len(df)} rows for {symbol}")
            return df
            
        except Exception as e:
            logger.error(f"Error fetching data for {symbol}: {e}")
            return pd.DataFrame()
    
    def fetch_all_symbols(self, 
                         start_date: Optional[str] = None,
                         end_date: Optional[str] = None) -> Dict[str, pd.DataFrame]:
        """
        Fetch data for all symbols
        
        Returns:
            Dictionary mapping symbol to DataFrame
        """
        data = {}
        for symbol in self.symbols:
            df = self.fetch_market_data(symbol, start_date, end_date)
            if not df.empty:
                data[symbol] = df
        
        return data
    
    def fetch_news_sentiment(self, symbol: str, days: int = 7) -> pd.DataFrame:
        """
        Fetch news articles and sentiment for a symbol
        
        Args:
            symbol: Stock ticker symbol
            days: Number of days to look back
            
        Returns:
            DataFrame with news and sentiment scores
        """
        try:
            # Get company name or use symbol
            ticker = yf.Ticker(symbol)
            try:
                company_name = ticker.info.get('longName', symbol)
            except:
                company_name = symbol.replace('-USD', '').replace('BTC', 'Bitcoin').replace('ETH', 'Ethereum')
            
            # Search for news
            self.google_news.clear()
            
            # Calculate date range
            from datetime import datetime, timedelta
            end_date = datetime.now()
            start_date = end_date - timedelta(days=days)
            
            # Set time range with both start and end
            try:
                self.google_news.set_time_range(
                    start_date.strftime('%m/%d/%Y'),
                    end_date.strftime('%m/%d/%Y')
                )
            except:
                # Fallback for different GoogleNews versions
                try:
                    self.google_news.set_period(f'{days}d')
                except:
                    pass  # Continue without time filter
            
            self.google_news.search(company_name)
            
            news_results = self.google_news.results()
            
            if not news_results:
                logger.warning(f"No news found for {symbol}")
                return pd.DataFrame()
            
            # Convert to DataFrame
            news_df = pd.DataFrame(news_results)
            
            # Add sentiment analysis using TextBlob
            from textblob import TextBlob
            
            def get_sentiment(text):
                if pd.isna(text):
                    return 0.0
                try:
                    return TextBlob(str(text)).sentiment.polarity
                except:
                    return 0.0
            
            news_df['sentiment'] = news_df['title'].apply(get_sentiment)
            news_df['symbol'] = symbol
            
            # Parse dates
            try:
                news_df['date'] = pd.to_datetime(news_df['date'], format='mixed', utc=True)
            except:
                try:
                    news_df['date'] = pd.to_datetime(news_df['date'])
                except:
                    news_df['date'] = datetime.now()
            
            logger.info(f"Fetched {len(news_df)} news articles for {symbol}")
            return news_df
            
        except Exception as e:
            logger.error(f"Error fetching news for {symbol}: {e}")
            return pd.DataFrame()
    
    def aggregate_daily_sentiment(self, news_df: pd.DataFrame) -> pd.DataFrame:
        """
        Aggregate news sentiment by day
        
        Args:
            news_df: DataFrame with news and sentiment
            
        Returns:
            DataFrame with daily average sentiment
        """
        if news_df.empty:
            return pd.DataFrame()
        
        # Group by date and calculate mean sentiment
        daily_sentiment = news_df.groupby(news_df['date'].dt.date).agg({
            'sentiment': ['mean', 'std', 'count']
        }).reset_index()
        
        daily_sentiment.columns = ['date', 'sentiment_mean', 'sentiment_std', 'news_count']
        daily_sentiment['date'] = pd.to_datetime(daily_sentiment['date'])
        
        return daily_sentiment
    
    def merge_market_and_sentiment(self, 
                                   market_df: pd.DataFrame, 
                                   sentiment_df: pd.DataFrame) -> pd.DataFrame:
        """
        Merge market data with sentiment data
        
        Args:
            market_df: DataFrame with market data
            sentiment_df: DataFrame with sentiment data
            
        Returns:
            Merged DataFrame
        """
        if market_df.empty:
            return pd.DataFrame()
        
        if sentiment_df.empty:
            # Add dummy sentiment columns
            market_df['sentiment_mean'] = 0.0
            market_df['sentiment_std'] = 0.0
            market_df['news_count'] = 0
            return market_df
        
        # Ensure date columns are datetime and available
        # Make a copy to avoid modifying original
        market_df = market_df.copy()
        sentiment_df = sentiment_df.copy()
        
        # Ensure 'date' is a column, not index
        if 'date' not in market_df.columns:
            market_df.reset_index(inplace=True)
            if 'Date' in market_df.columns:
                market_df.rename(columns={'Date': 'date'}, inplace=True)
            elif 'index' in market_df.columns:
                market_df.rename(columns={'index': 'date'}, inplace=True)
        
        market_df['date'] = pd.to_datetime(market_df['date'])
        sentiment_df['date'] = pd.to_datetime(sentiment_df['date'])
        
        # Remove timezone info to avoid merge conflicts
        # Convert both to timezone-naive for consistent merging
        if hasattr(market_df['date'].dtype, 'tz') and market_df['date'].dt.tz is not None:
            market_df['date'] = market_df['date'].dt.tz_localize(None)
        if hasattr(sentiment_df['date'].dtype, 'tz') and sentiment_df['date'].dt.tz is not None:
            sentiment_df['date'] = sentiment_df['date'].dt.tz_localize(None)
        
        # Normalize to date only (remove time component) for better matching
        market_df['date'] = pd.to_datetime(market_df['date'].dt.date)
        sentiment_df['date'] = pd.to_datetime(sentiment_df['date'].dt.date)
        
        # Merge on date
        merged = pd.merge(market_df, sentiment_df, on='date', how='left')
        
        # Fill missing sentiment values (avoid FutureWarning)
        merged = merged.fillna({
            'sentiment_mean': 0.0,
            'sentiment_std': 0.0,
            'news_count': 0
        })
        
        return merged
    
    def get_complete_dataset(self, 
                            symbol: str, 
                            start_date: Optional[str] = None,
                            end_date: Optional[str] = None) -> pd.DataFrame:
        """
        Get complete dataset with market data and sentiment
        
        Args:
            symbol: Stock ticker symbol
            start_date: Start date
            end_date: End date
            
        Returns:
            Complete DataFrame
        """
        # Fetch market data
        market_df = self.fetch_market_data(symbol, start_date, end_date)
        
        if market_df.empty:
            return pd.DataFrame()
        
        # Fetch news sentiment
        news_df = self.fetch_news_sentiment(symbol, days=30)
        sentiment_df = self.aggregate_daily_sentiment(news_df)
        
        # Merge
        complete_df = self.merge_market_and_sentiment(market_df, sentiment_df)
        
        logger.info(f"Complete dataset for {symbol}: {len(complete_df)} rows")
        return complete_df


class StreamingDataService:
    """Service for streaming real-time data"""
    
    def __init__(self, symbols: List[str]):
        self.symbols = symbols
        self.data_buffer = {symbol: [] for symbol in symbols}
    
    def get_latest_price(self, symbol: str) -> Optional[Dict]:
        """
        Get latest price for symbol
        
        Args:
            symbol: Stock ticker symbol
            
        Returns:
            Dictionary with latest price data
        """
        try:
            ticker = yf.Ticker(symbol)
            data = ticker.history(period='1d', interval='1m')
            
            if data.empty:
                return None
            
            latest = data.iloc[-1]
            return {
                'symbol': symbol,
                'timestamp': datetime.now(),
                'price': latest['Close'],
                'volume': latest['Volume'],
                'open': latest['Open'],
                'high': latest['High'],
                'low': latest['Low']
            }
            
        except Exception as e:
            logger.error(f"Error fetching latest price for {symbol}: {e}")
            return None
    
    def stream_prices(self, callback=None):
        """
        Stream prices for all symbols
        
        Args:
            callback: Function to call with each price update
        """
        while True:
            for symbol in self.symbols:
                price_data = self.get_latest_price(symbol)
                if price_data and callback:
                    callback(price_data)
                
            # Wait before next update
            import time
            time.sleep(60)  # Update every minute

