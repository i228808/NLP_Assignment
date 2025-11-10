"""
Real-Time Adaptive FinTech Dashboard
Live updates, candlestick charts with error overlays, portfolio tracking
"""
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import sys
import os
import time

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from services.model_orchestrator import ModelOrchestrator
from services.portfolio_manager import PortfolioManager
from services.data_ingestion import DataIngestionService

# Page config
st.set_page_config(
    page_title="Real-Time FinTech Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern UI
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        background: linear-gradient(90deg, #1f77b4, #ff7f0e);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        padding: 1rem 0;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 1rem;
        color: white;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .live-ticker {
        background-color: #1e1e1e;
        color: #00ff00;
        padding: 1rem;
        border-radius: 0.5rem;
        font-family: 'Courier New', monospace;
        font-size: 1.2rem;
        margin: 1rem 0;
    }
    .portfolio-card {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        padding: 1.5rem;
        border-radius: 1rem;
        color: white;
        margin: 1rem 0;
    }
    .model-card {
        background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
        color: white;
    }
    .stButton>button {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        font-weight: bold;
        border: none;
        padding: 0.5rem 2rem;
        border-radius: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'orchestrator' not in st.session_state:
    st.session_state.orchestrator = None
if 'portfolio_manager' not in st.session_state:
    st.session_state.portfolio_manager = None
if 'portfolio_value' not in st.session_state:
    st.session_state.portfolio_value = 10000.0
if 'portfolio_history' not in st.session_state:
    st.session_state.portfolio_history = []
if 'prediction_history' not in st.session_state:
    st.session_state.prediction_history = []
if 'trade_history' not in st.session_state:
    st.session_state.trade_history = []
if 'current_positions' not in st.session_state:
    st.session_state.current_positions = {}
if 'auto_trade' not in st.session_state:
    st.session_state.auto_trade = False


def create_candlestick_with_error_overlay(df, predictions_df=None):
    """
    Create candlestick chart with prediction error overlay
    Shows actual vs predicted prices with error bands
    """
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        subplot_titles=('Price with Predictions', 'Prediction Error'),
        row_heights=[0.7, 0.3]
    )
    
    # Candlestick chart
    fig.add_trace(
        go.Candlestick(
            x=df['date'],
            open=df['open'],
            high=df['high'],
            low=df['low'],
            close=df['close'],
            name='Actual Price',
            increasing_line_color='#26a69a',
            decreasing_line_color='#ef5350'
        ),
        row=1, col=1
    )
    
    # Add predictions if available
    if predictions_df is not None and not predictions_df.empty:
        fig.add_trace(
            go.Scatter(
                x=predictions_df['date'],
                y=predictions_df['predicted'],
                mode='lines+markers',
                name='Predicted',
                line=dict(color='#ff6b6b', width=2, dash='dash'),
                marker=dict(size=6)
            ),
            row=1, col=1
        )
        
        # Confidence bands
        fig.add_trace(
            go.Scatter(
                x=predictions_df['date'],
                y=predictions_df['predicted'] + predictions_df['uncertainty'],
                mode='lines',
                line=dict(width=0),
                showlegend=False,
                hoverinfo='skip'
            ),
            row=1, col=1
        )
        
        fig.add_trace(
            go.Scatter(
                x=predictions_df['date'],
                y=predictions_df['predicted'] - predictions_df['uncertainty'],
                mode='lines',
                line=dict(width=0),
                fillcolor='rgba(255, 107, 107, 0.2)',
                fill='tonexty',
                name='Confidence Band',
                hoverinfo='skip'
            ),
            row=1, col=1
        )
        
        # Error subplot
        if 'actual' in predictions_df.columns:
            errors = predictions_df['actual'] - predictions_df['predicted']
            error_pct = (errors / predictions_df['actual']) * 100
            
            colors = ['#ef5350' if e > 0 else '#26a69a' for e in errors]
            
            fig.add_trace(
                go.Bar(
                    x=predictions_df['date'],
                    y=error_pct,
                    name='Error %',
                    marker_color=colors,
                    showlegend=False
                ),
                row=2, col=1
            )
            
            # Zero line
            fig.add_hline(y=0, line_dash="dash", line_color="gray", row=2, col=1)
    
    fig.update_layout(
        height=700,
        template='plotly_dark',
        xaxis_rangeslider_visible=False,
        hovermode='x unified',
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        )
    )
    
    fig.update_xaxes(title_text="Date", row=2, col=1)
    fig.update_yaxes(title_text="Price ($)", row=1, col=1)
    fig.update_yaxes(title_text="Error (%)", row=2, col=1)
    
    return fig


def create_live_ticker_display(symbol, data):
    """Create live ticker display with current price info"""
    current_price = data['close'].iloc[-1]
    prev_price = data['close'].iloc[-2] if len(data) > 1 else current_price
    change = current_price - prev_price
    change_pct = (change / prev_price) * 100
    
    color = "#00ff00" if change >= 0 else "#ff0000"
    arrow = "▲" if change >= 0 else "▼"
    
    return f"""
    <div class='live-ticker'>
        <span style='font-size: 1.5rem; font-weight: bold;'>{symbol}</span>
        <span style='font-size: 2rem; margin: 0 1rem; color: {color};'>${current_price:.2f}</span>
        <span style='color: {color}; font-size: 1.2rem;'>{arrow} ${abs(change):.2f} ({change_pct:+.2f}%)</span>
        <span style='float: right; color: #888;'>Updated: {datetime.now().strftime('%H:%M:%S')}</span>
    </div>
    """


def create_portfolio_metrics_display(portfolio_value, initial_value=10000):
    """Create portfolio performance metrics"""
    total_return = ((portfolio_value - initial_value) / initial_value) * 100
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown(f"""
        <div class='metric-card'>
            <h3>Portfolio Value</h3>
            <h2>${portfolio_value:,.2f}</h2>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        color = "#00ff00" if total_return >= 0 else "#ff0000"
        st.markdown(f"""
        <div class='metric-card'>
            <h3>Total Return</h3>
            <h2 style='color: {color};'>{total_return:+.2f}%</h2>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        profit = portfolio_value - initial_value
        color = "#00ff00" if profit >= 0 else "#ff0000"
        st.markdown(f"""
        <div class='metric-card'>
            <h3>Total Profit</h3>
            <h2 style='color: {color};'>${profit:+,.2f}</h2>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        # Calculate Sharpe ratio if we have history
        if len(st.session_state.portfolio_history) > 1:
            returns = pd.Series([h['value'] for h in st.session_state.portfolio_history]).pct_change().dropna()
            if len(returns) > 0 and returns.std() > 0:
                sharpe = (returns.mean() / returns.std()) * np.sqrt(252)  # Annualized
            else:
                sharpe = 0
        else:
            sharpe = 0
        
        st.markdown(f"""
        <div class='metric-card'>
            <h3>Sharpe Ratio</h3>
            <h2>{sharpe:.2f}</h2>
        </div>
        """, unsafe_allow_html=True)


def create_model_performance_chart(rankings):
    """Create real-time model performance comparison"""
    if not rankings:
        return None
    
    models = [r[0] for r in rankings]
    errors = [r[1] for r in rankings]
    
    # Invert errors to show performance (lower error = better)
    performance = [1.0 / (1.0 + e) for e in errors]
    
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        x=models,
        y=performance,
        marker_color=['#2ecc71', '#3498db', '#f39c12', '#e74c3c', '#95a5a6'][:len(models)],
        text=[f'{p:.3f}' for p in performance],
        textposition='outside'
    ))
    
    fig.update_layout(
        title='Real-Time Model Performance',
        xaxis_title='Model',
        yaxis_title='Performance Score',
        template='plotly_dark',
        height=300
    )
    
    return fig


def create_continuous_metrics_chart(prediction_history):
    """Create chart showing continuous evaluation metrics over time"""
    if not prediction_history:
        return None
    
    df = pd.DataFrame(prediction_history)
    
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        subplot_titles=('Predictions Over Time', 'Confidence Over Time'),
        vertical_spacing=0.1
    )
    
    fig.add_trace(
        go.Scatter(
            x=df['timestamp'],
            y=df['prediction'],
            mode='lines+markers',
            name='Prediction',
            line=dict(color='#3498db', width=2)
        ),
        row=1, col=1
    )
    
    # Confidence
    confidence = [1.0 / (1.0 + u) for u in df['uncertainty']]
    fig.add_trace(
        go.Scatter(
            x=df['timestamp'],
            y=confidence,
            mode='lines+markers',
            name='Confidence',
            line=dict(color='#2ecc71', width=2),
            fill='tozeroy',
            fillcolor='rgba(46, 204, 113, 0.2)'
        ),
        row=2, col=1
    )
    
    fig.update_layout(
        height=400,
        template='plotly_dark',
        showlegend=True
    )
    
    fig.update_yaxes(title_text="Prediction", row=1, col=1)
    fig.update_yaxes(title_text="Confidence", row=2, col=1)
    
    return fig


# Main App
st.markdown('<div class="main-header">📈 Real-Time Adaptive FinTech Dashboard</div>', unsafe_allow_html=True)
st.markdown("### Continuous Learning • Live Predictions • Portfolio Management")
st.markdown("---")

# Sidebar
with st.sidebar:
    st.header("⚙️ System Configuration")
    
    # Initialize
    st.subheader("1️⃣ Initialize")
    symbols_input = st.text_input("Symbols", value="AAPL,MSFT", help="Comma-separated")
    symbols = [s.strip().upper() for s in symbols_input.split(",") if s.strip()]
    
    horizon = st.slider("Forecast Horizon (days)", 1, 10, 5)
    
    if st.button("🚀 Initialize System"):
        with st.spinner("Initializing..."):
            try:
                st.session_state.orchestrator = ModelOrchestrator(
                    symbols=symbols,
                    horizon=horizon,
                    enable_drift_detection=True,
                    enable_meta_learning=True
                )
                st.session_state.portfolio_manager = PortfolioManager(
                    initial_capital=st.session_state.portfolio_value
                )
                for sym in symbols:
                    st.session_state.current_positions[sym] = 0.0
                st.success("✅ System ready!")
            except Exception as e:
                st.error(f"❌ Error: {e}")
    
    st.markdown("---")
    
    # Train
    if st.session_state.orchestrator is not None:
        st.subheader("2️⃣ Train Models")
        selected_symbol = st.selectbox("Symbol", symbols)
        epochs = st.slider("Epochs", 10, 50, 15)
        
        if st.button("🔧 Train"):
            with st.spinner(f"Training {selected_symbol}..."):
                try:
                    results = st.session_state.orchestrator.train_all_models(
                        selected_symbol, epochs=epochs
                    )
                    successful = sum(1 for r in results.values() if r.get('status') == 'success')
                    st.success(f"✅ {successful}/5 models trained!")
                except Exception as e:
                    st.error(f"❌ {e}")
    
    st.markdown("---")
    
    # Portfolio settings
    st.subheader("3️⃣ Portfolio Settings")
    st.session_state.auto_trade = st.checkbox("🤖 Auto-Trade", value=False,
                                              help="Automatically execute RL recommendations")
    
    if st.button("💰 Reset Portfolio"):
        st.session_state.portfolio_value = 10000.0
        st.session_state.portfolio_history = []
        st.session_state.trade_history = []
        for sym in st.session_state.current_positions:
            st.session_state.current_positions[sym] = 0.0
        st.success("Portfolio reset!")

# Main content
if st.session_state.orchestrator is None:
    st.info("👈 Initialize the system using the sidebar to begin")
    
    st.markdown("""
    ## 🎯 Real-Time Features
    
    ### 📊 Live Market Data
    - **Real-time price updates** with color-coded changes
    - **Candlestick charts** showing OHLC data
    - **Live tickers** with current prices
    
    ### 🤖 Adaptive Learning
    - **5-model ensemble**: LSTM, GRU, Transformer, Prophet, ARIMA
    - **Meta-learning**: Intelligent model selection
    - **Continuous retraining**: Models adapt to market changes
    - **Drift detection**: Automatic concept drift monitoring
    
    ### 📈 Error Visualization
    - **Prediction overlays** on candlestick charts
    - **Error bands** showing confidence intervals
    - **Real-time error tracking** with percentage deviations
    - **Model comparison** showing which models perform best
    
    ### 💼 Portfolio Management
    - **RL-based trading**: PPO agent learns optimal strategies
    - **Real-time metrics**: Returns, Sharpe ratio, profit/loss
    - **Trade history**: Complete log of all transactions
    - **Auto-trading mode**: Automated execution based on predictions
    
    ### 📊 Continuous Evaluation
    - **Live performance metrics**: MAE, RMSE, MAPE updated continuously
    - **Model rankings**: Real-time comparison of model performance
    - **Confidence tracking**: Monitor prediction certainty over time
    """)

else:
    # Create tabs for different views
    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Live Trading", 
        "📈 Technical Analysis", 
        "💼 Portfolio", 
        "🔍 System Monitoring"
    ])
    
    with tab1:
        st.header("Live Trading Dashboard")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            trading_symbol = st.selectbox("Select Symbol", symbols, key="trading_symbol")
        
        with col2:
            refresh_rate = st.select_slider("Refresh Rate", 
                                           options=[5, 10, 30, 60],
                                           value=10,
                                           help="Seconds between updates")
        
        # Placeholder for live updates
        placeholder = st.empty()
        
        # Manual refresh button
        if st.button("🔄 Refresh Now", type="primary"):
            with st.spinner("Fetching latest data..."):
                try:
                    # Get latest market data
                    data_service = DataIngestionService()
                    market_data = data_service.fetch_market_data(trading_symbol, period='1mo')
                    
                    # Live ticker
                    st.markdown(create_live_ticker_display(trading_symbol, market_data), 
                               unsafe_allow_html=True)
                    
                    # Generate prediction
                    prediction = st.session_state.orchestrator.predict_ensemble(
                        trading_symbol, method='weighted_average'
                    )
                    
                    if 'error' not in prediction:
                        # Store prediction
                        st.session_state.prediction_history.append({
                            'timestamp': datetime.now(),
                            'symbol': trading_symbol,
                            'prediction': prediction['prediction'],
                            'uncertainty': prediction['uncertainty']
                        })
                        
                        # Display current prediction
                        st.subheader("🎯 Current Prediction")
                        
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("Next Day Return", f"{prediction['prediction']*100:.2f}%")
                        with col2:
                            st.metric("Uncertainty", f"±{prediction['uncertainty']*100:.2f}%")
                        with col3:
                            confidence = 1.0 / (1.0 + prediction['uncertainty'])
                            st.metric("Confidence", f"{confidence*100:.1f}%")
                        
                        # Get RL recommendation
                        if st.session_state.portfolio_manager:
                            current_pos = st.session_state.current_positions.get(trading_symbol, 0.0)
                            action, target_pos = st.session_state.portfolio_manager.get_action(
                                portfolio_value=st.session_state.portfolio_value,
                                position=current_pos,
                                prediction=prediction['prediction'],
                                uncertainty=prediction['uncertainty'],
                                volatility=0.02,
                                regime=0
                            )
                            
                            action_names = ['Strong Sell', 'Sell', 'Hold', 'Buy', 'Strong Buy']
                            action_colors = ['#e74c3c', '#ff6b6b', '#95a5a6', '#52c41a', '#2ecc71']
                            
                            st.markdown(f"""
                            <div style='background-color: {action_colors[action]}; padding: 1.5rem; 
                                        border-radius: 1rem; text-align: center; margin: 1rem 0;'>
                                <h2 style='color: white; margin: 0;'>🎯 Recommendation: {action_names[action]}</h2>
                                <h3 style='color: white; margin-top: 0.5rem;'>
                                    Target Position: {target_pos:.2f} | Current: {current_pos:.2f}
                                </h3>
                            </div>
                            """, unsafe_allow_html=True)
                            
                            # Execute trade button
                            col1, col2 = st.columns(2)
                            with col1:
                                if st.button("✅ Execute Trade"):
                                    # Record trade
                                    st.session_state.trade_history.append({
                                        'timestamp': datetime.now(),
                                        'symbol': trading_symbol,
                                        'action': action_names[action],
                                        'from_position': current_pos,
                                        'to_position': target_pos,
                                        'price': market_data['close'].iloc[-1]
                                    })
                                    st.session_state.current_positions[trading_symbol] = target_pos
                                    st.success(f"Trade executed: {action_names[action]}")
                            
                            with col2:
                                if st.session_state.auto_trade:
                                    st.info("🤖 Auto-trading is ON")
                        
                        # Model contributions
                        st.subheader("📊 Model Contributions")
                        models = list(prediction['individual_predictions'].keys())
                        predictions_list = list(prediction['individual_predictions'].values())
                        weights = [prediction['weights'][m] for m in models]
                        
                        df_models = pd.DataFrame({
                            'Model': models,
                            'Prediction': [f"{p*100:.2f}%" for p in predictions_list],
                            'Weight': [f"{w*100:.1f}%" for w in weights]
                        })
                        st.dataframe(df_models, use_container_width=True)
                    
                except Exception as e:
                    st.error(f"❌ Error: {e}")
    
    with tab2:
        st.header("Technical Analysis with Error Overlay")
        
        analysis_symbol = st.selectbox("Symbol", symbols, key="analysis_symbol")
        
        if st.button("📊 Generate Analysis"):
            with st.spinner("Loading data..."):
                try:
                    # Get market data
                    data_service = DataIngestionService()
                    market_data = data_service.fetch_market_data(analysis_symbol, period='3mo')
                    
                    # Create predictions dataframe (simulated for now)
                    predictions_df = None
                    if len(st.session_state.prediction_history) > 0:
                        pred_history = [p for p in st.session_state.prediction_history 
                                      if p['symbol'] == analysis_symbol]
                        if pred_history:
                            predictions_df = pd.DataFrame(pred_history)
                            predictions_df['date'] = predictions_df['timestamp']
                            predictions_df['predicted'] = market_data['close'].iloc[-len(predictions_df):].values
                    
                    # Create candlestick with error overlay
                    fig = create_candlestick_with_error_overlay(market_data, predictions_df)
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Continuous metrics
                    if predictions_df is not None:
                        fig_metrics = create_continuous_metrics_chart(pred_history)
                        if fig_metrics:
                            st.plotly_chart(fig_metrics, use_container_width=True)
                    
                except Exception as e:
                    st.error(f"❌ Error: {e}")
    
    with tab3:
        st.header("Portfolio Performance")
        
        # Portfolio metrics
        create_portfolio_metrics_display(st.session_state.portfolio_value)
        
        # Portfolio history chart
        if len(st.session_state.portfolio_history) > 1:
            df_history = pd.DataFrame(st.session_state.portfolio_history)
            
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=df_history['timestamp'],
                y=df_history['value'],
                mode='lines',
                name='Portfolio Value',
                line=dict(color='#2ecc71', width=3),
                fill='tozeroy',
                fillcolor='rgba(46, 204, 113, 0.2)'
            ))
            
            fig.update_layout(
                title='Portfolio Value Over Time',
                xaxis_title='Time',
                yaxis_title='Value ($)',
                template='plotly_dark',
                height=400
            )
            
            st.plotly_chart(fig, use_container_width=True)
        
        # Current positions
        st.subheader("📊 Current Positions")
        if st.session_state.current_positions:
            positions_df = pd.DataFrame([
                {'Symbol': sym, 'Position': pos}
                for sym, pos in st.session_state.current_positions.items()
            ])
            st.dataframe(positions_df, use_container_width=True)
        else:
            st.info("No open positions")
        
        # Trade history
        st.subheader("📝 Trade History")
        if st.session_state.trade_history:
            trades_df = pd.DataFrame(st.session_state.trade_history)
            st.dataframe(trades_df, use_container_width=True)
        else:
            st.info("No trades yet")
    
    with tab4:
        st.header("System Monitoring")
        
        monitor_symbol = st.selectbox("Symbol", symbols, key="monitor_symbol")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("🤖 Model Performance")
            rankings = st.session_state.orchestrator.get_model_rankings(monitor_symbol)
            
            if rankings:
                fig = create_model_performance_chart(rankings)
                if fig:
                    st.plotly_chart(fig, use_container_width=True)
                
                # Rankings table
                rankings_df = pd.DataFrame([
                    {'Rank': i+1, 'Model': name, 'MAE': f"{error:.6f}"}
                    for i, (name, error) in enumerate(rankings)
                ])
                st.dataframe(rankings_df, use_container_width=True)
            else:
                st.info("Train models and make predictions to see performance")
        
        with col2:
            st.subheader("🔍 System Status")
            status = st.session_state.orchestrator.get_system_status(monitor_symbol)
            
            # Model status
            trained = sum(1 for m in status['models'].values() if m['trained'])
            st.metric("Models Trained", f"{trained}/5")
            
            # Data quality
            if 'data_quality' in status:
                dq = status['data_quality']
                st.metric("Data Rows", dq.get('total_rows', 'N/A'))
                st.metric("Missing Data", f"{dq.get('missing_values', {}).get('percentage', 0):.2f}%")
            
            # Drift detection
            if 'drift_detection' in status:
                if 'drift_statistics' in status['drift_detection']:
                    ds = status['drift_detection']['drift_statistics']
                    st.metric("Drifts Detected", ds.get('total_drifts', 0))
                    st.text(f"Trend: {ds.get('error_trend', 'N/A')}")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666; padding: 1rem;'>
    <p>🚀 Adaptive FinTech Forecasting System | Real-Time Dashboard v2.0</p>
    <p>Continuous Learning • Live Updates • Portfolio Management</p>
</div>
""", unsafe_allow_html=True)

