"""
Interactive Visualization Dashboard
Streamlit-based dashboard for monitoring forecasts and portfolio performance
"""
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import settings
from services.data_ingestion import DataIngestionService
from services.feature_engineering import FeatureEngineeringService


def create_candlestick_chart(df: pd.DataFrame, predictions: pd.Series = None) -> go.Figure:
    """
    Create candlestick chart with predictions overlay
    
    Args:
        df: DataFrame with OHLCV data
        predictions: Series with predictions
        
    Returns:
        Plotly figure
    """
    
    fig = go.Figure()
    
    # Candlestick chart
    fig.add_trace(go.Candlestick(
        x=df['date'],
        open=df['open'],
        high=df['high'],
        low=df['low'],
        close=df['close'],
        name='Price',
        increasing_line_color='green',
        decreasing_line_color='red'
    ))
    
    # Predictions overlay
    if predictions is not None:
        fig.add_trace(go.Scatter(
            x=df['date'],
            y=predictions,
            mode='lines',
            name='Predicted',
            line=dict(color='blue', dash='dash', width=2)
        ))
        
        # Error shading
        error = np.abs(df['close'] - predictions)
        
        fig.add_trace(go.Scatter(
            x=df['date'],
            y=predictions + error,
            fill=None,
            mode='lines',
            line_color='rgba(255,0,0,0)',
            showlegend=False
        ))
        
        fig.add_trace(go.Scatter(
            x=df['date'],
            y=predictions - error,
            fill='tonexty',
            mode='lines',
            line_color='rgba(255,0,0,0)',
            fillcolor='rgba(255,0,0,0.2)',
            name='Error Range'
        ))
    
    fig.update_layout(
        title='Price Chart with Predictions',
        yaxis_title='Price',
        xaxis_title='Date',
        template='plotly_dark',
        xaxis_rangeslider_visible=False,
        height=600
    )
    
    return fig


def create_metrics_chart(metrics_df: pd.DataFrame) -> go.Figure:
    """
    Create metrics over time chart
    
    Args:
        metrics_df: DataFrame with metrics over time
        
    Returns:
        Plotly figure
    """
    
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=('MAE', 'RMSE', 'MAPE (%)', 'Directional Accuracy (%)'),
        specs=[[{'secondary_y': False}, {'secondary_y': False}],
               [{'secondary_y': False}, {'secondary_y': False}]]
    )
    
    # MAE
    fig.add_trace(
        go.Scatter(x=metrics_df.index, y=metrics_df['mae'], name='MAE', line=dict(color='blue')),
        row=1, col=1
    )
    
    # RMSE
    fig.add_trace(
        go.Scatter(x=metrics_df.index, y=metrics_df['rmse'], name='RMSE', line=dict(color='red')),
        row=1, col=2
    )
    
    # MAPE
    fig.add_trace(
        go.Scatter(x=metrics_df.index, y=metrics_df['mape'], name='MAPE', line=dict(color='green')),
        row=2, col=1
    )
    
    # Directional Accuracy
    fig.add_trace(
        go.Scatter(x=metrics_df.index, y=metrics_df['directional_accuracy'], 
                  name='Dir. Accuracy', line=dict(color='purple')),
        row=2, col=2
    )
    
    fig.update_layout(
        height=600,
        showlegend=False,
        template='plotly_dark',
        title_text="Performance Metrics Over Time"
    )
    
    return fig


def create_portfolio_chart(portfolio_history: list, benchmark: list = None) -> go.Figure:
    """
    Create portfolio value chart
    
    Args:
        portfolio_history: List of portfolio values over time
        benchmark: Optional benchmark values
        
    Returns:
        Plotly figure
    """
    
    fig = go.Figure()
    
    # Portfolio value
    fig.add_trace(go.Scatter(
        y=portfolio_history,
        mode='lines',
        name='Portfolio',
        line=dict(color='green', width=2)
    ))
    
    # Benchmark
    if benchmark is not None:
        fig.add_trace(go.Scatter(
            y=benchmark,
            mode='lines',
            name='Buy & Hold',
            line=dict(color='blue', width=2, dash='dash')
        ))
    
    fig.update_layout(
        title='Portfolio Value Over Time',
        yaxis_title='Value ($)',
        xaxis_title='Time',
        template='plotly_dark',
        height=400
    )
    
    return fig


def create_model_comparison_chart(model_metrics: pd.DataFrame) -> go.Figure:
    """
    Create model comparison bar chart
    
    Args:
        model_metrics: DataFrame with model metrics
        
    Returns:
        Plotly figure
    """
    
    fig = go.Figure()
    
    metrics = ['mae', 'rmse', 'mape']
    colors = ['blue', 'red', 'green']
    
    for metric, color in zip(metrics, colors):
        if metric in model_metrics.columns:
            fig.add_trace(go.Bar(
                x=model_metrics.index,
                y=model_metrics[metric],
                name=metric.upper(),
                marker_color=color
            ))
    
    fig.update_layout(
        title='Model Performance Comparison',
        yaxis_title='Error',
        xaxis_title='Model',
        template='plotly_dark',
        barmode='group',
        height=400
    )
    
    return fig


def main():
    """Main dashboard application"""
    
    st.set_page_config(
        page_title="Adaptive FinTech Forecasting Dashboard",
        page_icon="📈",
        layout="wide"
    )
    
    st.title("🚀 Adaptive FinTech Forecasting System")
    st.markdown("### Temporal Ensemble with Meta-Learning Orchestrator")
    
    # Sidebar
    st.sidebar.header("Configuration")
    
    # Symbol selection
    symbol = st.sidebar.selectbox(
        "Select Symbol",
        settings.yahoo_finance_symbols
    )
    
    # Date range
    days_back = st.sidebar.slider("Days of Historical Data", 30, 365, 180)
    
    # Refresh button
    if st.sidebar.button("Refresh Data"):
        st.cache_data.clear()
    
    # Fetch data
    with st.spinner(f"Fetching data for {symbol}..."):
        try:
            data_service = DataIngestionService([symbol])
            end_date = datetime.now()
            start_date = end_date - timedelta(days=days_back)
            
            df = data_service.fetch_market_data(
                symbol,
                start_date=start_date.strftime('%Y-%m-%d'),
                end_date=end_date.strftime('%Y-%m-%d')
            )
            
            if df.empty:
                st.error(f"No data available for {symbol}")
                return
            
            # Feature engineering
            feature_service = FeatureEngineeringService()
            df = feature_service.engineer_features(df, include_targets=False)
            
        except Exception as e:
            st.error(f"Error fetching data: {e}")
            return
    
    # Main content
    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Price Chart", 
        "📈 Performance Metrics", 
        "💼 Portfolio", 
        "🤖 Models"
    ])
    
    # Tab 1: Price Chart
    with tab1:
        st.subheader(f"{symbol} Price Chart")
        
        # For demo, create synthetic predictions
        predictions = df['close'].rolling(window=5).mean()
        
        fig = create_candlestick_chart(df, predictions)
        st.plotly_chart(fig, use_container_width=True)
        
        # Statistics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Current Price", f"${df['close'].iloc[-1]:.2f}",
                     f"{((df['close'].iloc[-1] - df['close'].iloc[-2]) / df['close'].iloc[-2] * 100):.2f}%")
        
        with col2:
            st.metric("52W High", f"${df['high'].max():.2f}")
        
        with col3:
            st.metric("52W Low", f"${df['low'].min():.2f}")
        
        with col4:
            volatility = df['returns'].std() * np.sqrt(252) * 100 if 'returns' in df.columns else 0
            st.metric("Volatility", f"{volatility:.2f}%")
    
    # Tab 2: Performance Metrics
    with tab2:
        st.subheader("Model Performance Metrics")
        
        # Create synthetic metrics for demo
        dates = pd.date_range(end=datetime.now(), periods=50, freq='D')
        metrics_df = pd.DataFrame({
            'mae': np.random.uniform(0.5, 2.0, 50),
            'rmse': np.random.uniform(1.0, 3.0, 50),
            'mape': np.random.uniform(2.0, 5.0, 50),
            'directional_accuracy': np.random.uniform(50, 70, 50)
        }, index=dates)
        
        fig = create_metrics_chart(metrics_df)
        st.plotly_chart(fig, use_container_width=True)
        
        # Current metrics
        st.subheader("Current Performance")
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("MAE", f"{metrics_df['mae'].iloc[-1]:.4f}")
        with col2:
            st.metric("RMSE", f"{metrics_df['rmse'].iloc[-1]:.4f}")
        with col3:
            st.metric("MAPE", f"{metrics_df['mape'].iloc[-1]:.2f}%")
        with col4:
            st.metric("Dir. Accuracy", f"{metrics_df['directional_accuracy'].iloc[-1]:.2f}%")
    
    # Tab 3: Portfolio
    with tab3:
        st.subheader("Portfolio Performance")
        
        # Synthetic portfolio data
        initial_capital = 10000
        portfolio_history = [initial_capital * (1 + np.random.normal(0.001, 0.02, 1)[0]) ** i 
                            for i in range(100)]
        benchmark = [initial_capital * (1 + 0.0005) ** i for i in range(100)]
        
        fig = create_portfolio_chart(portfolio_history, benchmark)
        st.plotly_chart(fig, use_container_width=True)
        
        # Portfolio metrics
        col1, col2, col3, col4 = st.columns(4)
        
        total_return = (portfolio_history[-1] - initial_capital) / initial_capital * 100
        returns = np.diff(portfolio_history) / portfolio_history[:-1]
        sharpe = np.mean(returns) / np.std(returns) * np.sqrt(252)
        
        with col1:
            st.metric("Portfolio Value", f"${portfolio_history[-1]:.2f}")
        with col2:
            st.metric("Total Return", f"{total_return:.2f}%")
        with col3:
            st.metric("Sharpe Ratio", f"{sharpe:.2f}")
        with col4:
            max_dd = -15.5  # Placeholder
            st.metric("Max Drawdown", f"{max_dd:.2f}%")
    
    # Tab 4: Models
    with tab4:
        st.subheader("Model Ensemble Performance")
        
        # Synthetic model metrics
        models = ['LSTM', 'Transformer', 'GRU', 'Prophet', 'ARIMA']
        model_metrics = pd.DataFrame({
            'mae': np.random.uniform(0.5, 2.0, len(models)),
            'rmse': np.random.uniform(1.0, 3.0, len(models)),
            'mape': np.random.uniform(2.0, 5.0, len(models))
        }, index=models)
        
        fig = create_model_comparison_chart(model_metrics)
        st.plotly_chart(fig, use_container_width=True)
        
        # Model weights
        st.subheader("Current Ensemble Weights")
        weights = np.random.dirichlet(np.ones(len(models)))
        
        weight_df = pd.DataFrame({
            'Model': models,
            'Weight': weights,
            'Weight %': weights * 100
        })
        
        st.dataframe(weight_df.style.format({'Weight': '{:.4f}', 'Weight %': '{:.2f}%'}))
        
        # Best model
        best_model = model_metrics['mae'].idxmin()
        st.success(f"🏆 Best Performing Model: **{best_model}** (MAE: {model_metrics.loc[best_model, 'mae']:.4f})")
    
    # Footer
    st.sidebar.markdown("---")
    st.sidebar.info(
        "**Adaptive FinTech Forecasting System**\n\n"
        "Features:\n"
        "- Meta-Learning Model Router\n"
        "- Temporal Pyramid Ensemble\n"
        "- Drift Detection\n"
        "- RL Portfolio Manager"
    )


if __name__ == "__main__":
    main()

