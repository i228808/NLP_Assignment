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
from services.data_ingestion import DataIngestionService
from services.evaluation import ContinuousEvaluator
from config import settings # Import settings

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
if 'last_close' not in st.session_state:
    st.session_state.last_close = {}
if 'last_prediction_return' not in st.session_state:
    st.session_state.last_prediction_return = {}
if 'last_prediction_time' not in st.session_state:
    st.session_state.last_prediction_time = {}
if 'evaluators' not in st.session_state:
    st.session_state.evaluators = {}
if 'universe_loaded' not in st.session_state:
    st.session_state.universe_loaded = False
if 'simulation' not in st.session_state:
    st.session_state.simulation = {
        'running': False,
        'symbol': None,
        'data': None,
        'index': 0,
        'interval_sec': 2,
        'last_tick': datetime.now(),
        'pred_per_model': {},
        'pred_ensemble': [],
        'actuals': [],
        'dates': []
    }
if 'last_mark_price' not in st.session_state:
    st.session_state.last_mark_price = {}
if 'overall_portfolio_value' not in st.session_state:
    st.session_state.overall_portfolio_value = 0.0
if 'all_trade_results' not in st.session_state:
    st.session_state.all_trade_results = []
if 'overall_performance_metrics' not in st.session_state:
    st.session_state.overall_performance_metrics = {}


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

def load_top_universe():
    """Load top 500 stocks (S&P 500) and top cryptos"""
    try:
        sp500 = pd.read_html("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies")[0]
        tickers = sp500['Symbol'].tolist()
        tickers = [t.replace('.', '-') for t in tickers]
    except Exception:
        tickers = ["AAPL","MSFT","GOOGL","AMZN","META","NVDA","BRK-B","JPM","V","TSLA"]
    cryptos = ["BTC-USD","ETH-USD","BNB-USD","SOL-USD","XRP-USD","ADA-USD","DOGE-USD","AVAX-USD","TRX-USD","LINK-USD"]
    return (tickers[:500] if len(tickers) >= 500 else tickers) + cryptos

def create_live_multi_model_chart(df, dates, preds_by_model, ensemble_series=None, actual_returns=None):
    """Candlestick with per-model/ensemble overlays, plus error and disagreement"""
    print(f"[DEBUG_CHART] create_live_multi_model_chart received - ensemble_series: {ensemble_series}, preds_by_model: {preds_by_model}") # DEBUG
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.05, row_heights=[0.7,0.3])
    
    # Combine actual dates from df with prediction dates to set x-axis range correctly
    all_dates = pd.to_datetime(df['date']).tolist() + [pd.to_datetime(d) for d in dates]
    all_dates = sorted(list(set(all_dates)))

    fig.add_trace(go.Candlestick(
        x=df['date'], open=df['open'], high=df['high'], low=df['low'], close=df['close'],
        name='Actual', increasing_line_color='#26a69a', decreasing_line_color='#ef5350'
    ), row=1, col=1)
    colors = ['#ff6b6b','#4ecdc4','#45b7d1','#f7dc6f','#bb8fce']
    
    # Convert df['date'] to datetime and ensure timezone consistency
    df['date'] = pd.to_datetime(df['date']).dt.tz_convert('UTC').dt.tz_localize(None) # Convert to UTC, then remove tz for comparison
    # Map dates in df to their close prices for easy lookup
    df_close_map = pd.Series(df['close'].values, index=pd.to_datetime(df['date'].values))
    
    print(f"[DEBUG_CHART] df_close_map for base price lookup: {df_close_map}") # DEBUG

    base_prices = []
    for pred_date_str in dates:
        pred_date = pd.to_datetime(pred_date_str).tz_convert('UTC').tz_localize(None) # Convert pred_date to UTC and remove tz
        
        # Find the actual close price of the day *before* the prediction date from the available df
        # This is the price from which the predicted return is applied
        prev_day_close = df_close_map.get(pred_date - pd.Timedelta(days=1))
        
        # If the previous day's close is not found (e.g., weekend or start of data),
        # try to find the closest available previous close.
        if pd.isna(prev_day_close):
            # Attempt to find the last available close price up to the prediction date
            valid_prev_closes = df_close_map[df_close_map.index < pred_date]
            if not valid_prev_closes.empty:
                prev_day_close = valid_prev_closes.iloc[-1]
            else:
                prev_day_close = np.nan # Still NaN if no previous data
        
        base_prices.append(prev_day_close)
    
    base = np.array(base_prices)
    
    print(f"[DEBUG_CHART] Calculated base prices: {base}") # DEBUG

    for idx, (m, series) in enumerate(preds_by_model.items()):
        if len(series) > 0 and len(dates) == len(series):
            # Use the robustly calculated base prices
            yvals = (base * (1.0 + np.array(series))).astype(float)
            print(f"[DEBUG_CHART] {m} - series: {np.array(series)}, yvals: {yvals}") # DEBUG
            fig.add_trace(go.Scatter(
                x=dates, y=yvals, mode='lines+markers', name=m, # Changed mode to lines+markers
                line=dict(color=colors[idx % len(colors)], width=2, dash='dash'),
                marker=dict(size=4) # Added markers
            ), row=1, col=1)
    
    # Ensemble overlay (optional)
    if ensemble_series and len(ensemble_series) == len(dates):
        # Use the robustly calculated base prices
        yvals = (base * (1.0 + np.array(ensemble_series))).astype(float)
        print(f"[DEBUG_CHART] Ensemble - ensemble_series: {np.array(ensemble_series)}, yvals: {yvals}") # DEBUG
        fig.add_trace(go.Scatter(
            x=dates, y=yvals, mode='lines+markers', name='Ensemble',
            line=dict(color='#ffffff', width=3),
            marker=dict(size=5, symbol='star') # Added markers for ensemble
        ), row=1, col=1)
    
    # Error and disagreement (row 2)
    # Error = |ensemble_return - actual_return|
    if ensemble_series and actual_returns and len(ensemble_series) == len(actual_returns) == len(dates):
        err = np.abs(np.array(ensemble_series) - np.array(actual_returns))
        print(f"[DEBUG_CHART] Error subplot - ensemble_series: {np.array(ensemble_series)}, actual_returns: {np.array(actual_returns)}, err: {err}") # DEBUG
        fig.add_trace(go.Bar(x=dates, y=err, name='Abs Error (ret)', marker_color='#f39c12'), row=2, col=1)
    
    # Disagreement line (std of returns across models)
    if preds_by_model and all(len(v) > 0 for v in preds_by_model.values()):
        min_len = min(len(v) for v in preds_by_model.values())
        if min_len > 0:
            arr = np.array([v[:min_len] for v in preds_by_model.values()])
            spread = np.std(arr, axis=0)
            fig.add_trace(go.Scatter(x=dates[:min_len], y=spread, mode='lines', name='Model Disagreement', line=dict(color='#e74c3c', width=2)), row=2, col=1)
    fig.update_layout(template='plotly_dark', hovermode='x unified', height=500,
                      margin=dict(t=20,b=20,l=20,r=20),
                      xaxis=dict(range=[all_dates[0], all_dates[-1]])) # Set x-axis range dynamically
    fig.update_yaxes(title_text="Price", row=1, col=1, fixedrange=False) # Ensure y-axis scales dynamically
    fig.update_yaxes(title_text="Error/Disagreement", row=2, col=1)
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
    
    # One-click initialize with Top 500 + Crypto
    if st.button("🚀 Initialize with Top 500 + Crypto"):
        with st.spinner("Loading universe and initializing..."):
            try:
                top_symbols = load_top_universe()
                st.session_state.orchestrator = ModelOrchestrator(
                    symbols=top_symbols,
                    settings_obj=settings, # Pass the settings object
                    horizon=horizon,
                    enable_drift_detection=True,
                    enable_meta_learning=True
                )
                # st.session_state.portfolio_manager = PortfolioManager( # Removed
                #     initial_capital=st.session_state.portfolio_value
                # )
                # st.session_state.learning_engine = ContinuousLearningEngine( # Removed
                #     top_symbols,
                #     st.session_state.orchestrator.data_pipeline
                # )
                st.session_state.portfolio_value = 10000.0 # Initialize portfolio value
                st.session_state.portfolio_history = [] # Initialize portfolio history
                st.session_state.trade_history = [] # Initialize trade history
                for sym in top_symbols:
                    st.session_state.current_positions[sym] = 0.0
                    st.session_state.evaluators[sym] = ContinuousEvaluator(window_size=200)
                st.success(f"✅ Initialized with {len(top_symbols)} instruments")
            except Exception as e:
                st.error(f"❌ Error: {e}")
    
    if st.button("🚀 Initialize System"):
        with st.spinner("Initializing..."):
            try:
                st.session_state.orchestrator = ModelOrchestrator(
                    symbols=symbols,
                    settings_obj=settings, # Pass the settings object
                    horizon=horizon,
                    enable_drift_detection=True,
                    enable_meta_learning=True
                )
                # st.session_state.portfolio_manager = PortfolioManager( # Removed
                #     initial_capital=st.session_state.portfolio_value
                # )
                # # Initialize continuous learning engine for online fine-tuning # Removed
                # st.session_state.learning_engine = ContinuousLearningEngine( # Removed
                #     symbols,
                #     st.session_state.orchestrator.data_pipeline
                # ) # Removed
                st.session_state.portfolio_value = 10000.0 # Initialize portfolio value
                st.session_state.portfolio_history = [] # Initialize portfolio history
                st.session_state.trade_history = [] # Initialize trade history
                for sym in symbols:
                    st.session_state.current_positions[sym] = 0.0
                    st.session_state.evaluators[sym] = ContinuousEvaluator(window_size=200)
                st.success("✅ System ready!")
            except Exception as e:
                st.error(f"❌ Error: {e}")
    
    st.markdown("---")
    
    # Train
    if st.session_state.orchestrator is not None:
        st.subheader("2️⃣ Train Models")
        selected_symbol = st.selectbox("Symbol", symbols)
        epochs = st.slider("Epochs", 10, 50, 15)
        global_training = st.checkbox("Global Training (pooled across all symbols)", value=False,
                                      help="Train one set of models on pooled data from all symbols")
        
        if st.button("📥 Load Top 500 + Crypto"):
            try:
                top_symbols = load_top_universe()
                st.session_state.universe_loaded = True
                st.session_state['loaded_symbols'] = top_symbols
                st.success(f"Loaded {len(top_symbols)} instruments")
                st.info("Paste them into the Symbols box above to initialize the system with this universe.")
            except Exception as e:
                st.error(f"Failed to load universe: {e}")
        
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
        
        # Batch train for all symbols
        if st.button("🧠 Train All Symbols"):
            try:
                if global_training:
                    with st.spinner("Global training on pooled data..."):
                        results = st.session_state.orchestrator.train_global_models(symbols, epochs=epochs)
                        if results.get('status') == 'success':
                            st.success("✅ Global models trained on pooled market + crypto data")
                        else:
                            st.warning("⚠️ Global training incomplete")
                else:
                    progress = st.progress(0, text="Training all symbols...")
                    total = len(symbols)
                    for idx, sym in enumerate(symbols):
                        with st.spinner(f"Training {sym}..."):
                            st.session_state.orchestrator.train_all_models(sym, epochs=epochs)
                        progress.progress(int(((idx + 1) / total) * 100), text=f"Completed {idx+1}/{total}")
                    st.success("✅ All symbols trained and saved")
            except Exception as e:
                st.error(f"❌ Batch training error: {e}")
    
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
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "📊 Live Trading", 
        "📈 Technical Analysis", 
        "💼 Portfolio", 
        "🔍 System Monitoring",
        "📊 Continuous Evaluation",
        "🟢 Live Simulation"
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
        
        st.subheader("Ensemble Method")
        ensemble_method = st.radio(
            "Select ensemble",
            ["Weighted Average", "Meta-Learning", "Best Model", "Simple Average"],
            horizontal=True,
            key="ensemble_method_choice"
        )
        method_map = {
            "Weighted Average": "weighted_average",
            "Meta-Learning": "meta_learning",
            "Best Model": "best_model",
            "Simple Average": "simple_average"
        }
        
        # Placeholder for live updates
        placeholder = st.empty()
        
        # Manual refresh button
        if st.button("🔄 Refresh Now", type="primary"):
            with st.spinner("Fetching latest data..."):
                try:
                    # Get latest market data
                    data_service = DataIngestionService(symbols) # Use local symbols list for ingestion
                    market_data_raw = data_service.fetch_market_data(trading_symbol, interval='1d')
                    if market_data_raw.empty:
                        st.warning(f"No market data found for {trading_symbol}")
                        st.stop()
                    
                    # Ensure 'date' column is datetime and sorted
                    market_data_raw['date'] = pd.to_datetime(market_data_raw['date'])
                    market_data_raw = market_data_raw.sort_values('date').reset_index(drop=True)

                    current_price = float(market_data_raw['close'].iloc[-1])

                    # Live ticker
                    st.markdown(create_live_ticker_display(trading_symbol, market_data_raw), 
                               unsafe_allow_html=True)
                    
                    # Make trading decision and get updated portfolio state
                    action_id, target_pos_from_rl, updated_portfolio_summary = \
                        st.session_state.orchestrator.make_trading_decision(trading_symbol, current_price)
                    
                    # Update session state with the actual portfolio data from orchestrator
                    st.session_state.portfolio_value = updated_portfolio_summary['current_value']
                    st.session_state.portfolio_history = st.session_state.orchestrator.get_portfolio_history(trading_symbol)
                    st.session_state.current_positions[trading_symbol] = updated_portfolio_summary['current_position']

                    # Get ensemble prediction details for display
                    ensemble_result = st.session_state.orchestrator.predict_ensemble(
                        trading_symbol, method=method_map[ensemble_method]
                    )
                    prediction = ensemble_result.get('prediction', 0.0)
                    uncertainty = ensemble_result.get('uncertainty', 0.0)
                    weights = ensemble_result.get('weights', {})
                    individual_predictions = ensemble_result.get('individual_predictions', {})
                    
                    # Update orchestrator with actual value (if available and not already handled by simulation)
                    # This part needs to be carefully handled to avoid double-counting or incorrect updates
                    # For a true live system, a separate mechanism would feed actuals to the orchestrator.
                    # For now, we'll assume the orchestrator's internal data ingestion handles it implicitly with 'make_trading_decision'

                    # Display current prediction
                    st.subheader("🎯 Current Prediction")
                    
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Next Day Return", f"{prediction*100:.2f}%")
                    with col2:
                        st.metric("Uncertainty", f"±{uncertainty*100:.2f}%")
                    with col3:
                        confidence = 1.0 / (1.0 + uncertainty)
                        st.metric("Confidence", f"{confidence*100:.1f}%")
                    
                    # Show weights if available
                    if weights:
                        st.markdown("#### ⚖️ Ensemble Weights")
                        wdf = pd.DataFrame({
                            'Model': list(weights.keys()),
                            'Weight': [f"{w*100:.1f}%" for w in weights.values()]
                        })
                        st.dataframe(wdf, use_container_width=True)
                    
                    # Display RL recommendation
                    action_names = ['Strong Sell', 'Sell', 'Hold', 'Buy', 'Strong Buy']
                    action_colors = ['#e74c3c', '#ff6b6b', '#95a5a6', '#52c41a', '#2ecc71']
                    
                    st.markdown(f"""
                    <div style='background-color: {action_colors[action_id]}; padding: 1.5rem; 
                                border-radius: 1rem; text-align: center; margin: 1rem 0;'>
                        <h2 style='color: white; margin: 0;'>🎯 Recommendation: {action_names[action_id]}</h2>
                        <h3 style='color: white; margin-top: 0.5rem;'>
                            Target Position: {target_pos_from_rl:.2f} | Current: {updated_portfolio_summary['current_position']:.2f}
                        </h3>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Execute trade button
                    col1, col2 = st.columns(2)
                    with col1:
                        if st.button("✅ Execute Trade"):
                            # In a real system, this would trigger an actual trade. Here we just log.
                            st.session_state.trade_history.append({
                                'timestamp': datetime.now(),
                                'symbol': trading_symbol,
                                'action': action_names[action_id],
                                'from_position': updated_portfolio_summary['current_position'],
                                'to_position': target_pos_from_rl,
                                'price': current_price
                            })
                            st.session_state.current_positions[trading_symbol] = target_pos_from_rl
                            st.success(f"Trade executed: {action_names[action_id]}")
                    
                    with col2:
                        if st.session_state.auto_trade:
                            # Auto-execute recommended trade
                            st.session_state.trade_history.append({
                                'timestamp': datetime.now(),
                                'symbol': trading_symbol,
                                'action': action_names[action_id] + " (AUTO)",
                                'from_position': updated_portfolio_summary['current_position'],
                                'to_position': target_pos_from_rl,
                                'price': current_price
                            })
                            st.session_state.current_positions[trading_symbol] = target_pos_from_rl
                            st.success("🤖 Auto-trade executed")
                    
                    # Model contributions
                    st.subheader("📊 Model Contributions")
                    if individual_predictions:
                        models_list = list(individual_predictions.keys())
                        predictions_values = list(individual_predictions.values())
                        weights_values = [weights.get(m, 0.0) for m in models_list]
                        
                        df_models = pd.DataFrame({
                            'Model': models_list,
                            'Prediction': [f"{p*100:.2f}%" for p in predictions_values],
                            'Weight': [f"{w*100:.1f}%" for w in weights_values]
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
                    # Get market data for the last few months (e.g., 3 months)
                    data_service = DataIngestionService(symbols)
                    market_data = data_service.fetch_market_data(analysis_symbol, period='3mo')
                    market_data['date'] = pd.to_datetime(market_data['date'])
                    market_data = market_data.sort_values('date').reset_index(drop=True)
                    
                    if market_data.empty:
                        st.warning(f"No market data found for {analysis_symbol}")
                        st.stop()

                    # Get historical predictions from the orchestrator (if available)
                    # This part assumes that `orchestrator.predict_ensemble` can provide historical predictions
                    # For a full backtest visualization, this would typically involve a loop over historical data.
                    # For simplicity, we'll try to get the last known predictions for plotting.
                    prediction_results = st.session_state.orchestrator.predict_ensemble(
                        analysis_symbol, method=method_map[ensemble_method]
                    )
                    
                    predictions_df = None
                    evaluator = st.session_state.evaluators.get(analysis_symbol)
                    if evaluator and evaluator.predictions_history and evaluator.actuals_history and evaluator.timestamps:
                        # Use the history from ContinuousEvaluator
                        predictions_df = pd.DataFrame({
                            'date': [pd.to_datetime(ts) for ts in evaluator.timestamps],
                            'predicted': list(evaluator.predictions_history),
                            'actual': list(evaluator.actuals_history),
                            'uncertainty': [0.0] * len(evaluator.predictions_history) # Placeholder, actual uncertainty should be stored/retrieved
                        })
                        # Filter predictions_df to match the market_data date range for overlay
                        predictions_df = predictions_df[predictions_df['date'] >= market_data['date'].min()]
                        predictions_df = predictions_df[predictions_df['date'] <= market_data['date'].max() + timedelta(days=1)] # Include next day for prediction

                    elif 'prediction' in prediction_results and 'uncertainty' in prediction_results:
                        # If no history from evaluator, show just the latest prediction as a single point
                        last_market_date = market_data['date'].iloc[-1]
                        next_prediction_date = last_market_date + timedelta(days=1)

                        predictions_df = pd.DataFrame({
                            'date': [next_prediction_date],
                            'predicted': [prediction_results['prediction']],
                            'uncertainty': [prediction_results['uncertainty']],
                            'actual': [np.nan] 
                        })

                    # Create candlestick with error overlay
                    fig = create_candlestick_with_error_overlay(market_data, predictions_df)
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Continuous metrics (using evaluator history if available)
                    if evaluator and evaluator.predictions_history:
                        eval_df = pd.DataFrame({
                            'timestamp': list(evaluator.timestamps),
                            'prediction': list(evaluator.predictions_history),
                            'actual': list(evaluator.actuals_history)
                        })
                        eval_df['uncertainty'] = [0.0] * len(eval_df) # Placeholder for now, refine later

                        fig_metrics = create_continuous_metrics_chart(eval_df)
                        if fig_metrics:
                            st.plotly_chart(fig_metrics, use_container_width=True)
                        
                        st.caption("Metrics update once the next actual price is observed after a prediction.")

                except Exception as e:
                    st.error(f"❌ Error: {e}")
    
    with tab3:
        st.header("Portfolio Performance")
        
        if st.session_state.orchestrator:
            symbols_in_orchestrator = st.session_state.orchestrator.symbols
            
            st.subheader("🌐 Overall Portfolio Metrics")

            # Button to execute multi-asset trades
            if st.button("🚀 Execute Multi-Asset Trades (All Symbols)", type="primary"):
                with st.spinner("Executing trades across all assets..."):
                    try:
                        multi_asset_trade_results = st.session_state.orchestrator.execute_multi_asset_trades(symbols_in_orchestrator)
                        st.session_state.overall_portfolio_value = multi_asset_trade_results.get('overall_portfolio_value', 0.0)
                        st.session_state.all_trade_results = multi_asset_trade_results.get('all_trade_results', [])
                        st.session_state.overall_performance_metrics = multi_asset_trade_results.get('overall_performance_metrics', {})
                        st.success("Multi-asset trades executed successfully!")
                    except Exception as e:
                        st.error(f"Error executing multi-asset trades: {e}")

            # Display overall portfolio value (sum of individual portfolio values)
            overall_value = sum(st.session_state.orchestrator.portfolio_managers[s].get_portfolio_summary().get('current_value', 0.0)
                                for s in symbols_in_orchestrator if s in st.session_state.orchestrator.portfolio_managers)
            st.session_state.overall_portfolio_value = overall_value

            col1, col2, col3 = st.columns(3)
            with col1:
                st.markdown(f"""
                <div class='metric-card'>
                    <h3>Overall Portfolio Value</h3>
                    <h2>${st.session_state.overall_portfolio_value:,.2f}</h2>
                </div>
                """, unsafe_allow_html=True)
            
            overall_metrics = st.session_state.overall_performance_metrics # From the last multi-asset trade execution
            if not overall_metrics:
                overall_metrics = st.session_state.orchestrator._aggregate_portfolio_performance_metrics(symbols_in_orchestrator)
            
            with col2:
                overall_return = overall_metrics.get('overall_total_return', 0.0)
                color = "#00ff00" if overall_return >= 0 else "#ff0000"
                st.markdown(f"""
                <div class='metric-card'>
                    <h3>Overall Total Return</h3>
                    <h2 style='color: {color};'>{overall_return:+.2f}%</h2>
                </div>
                """, unsafe_allow_html=True)
            with col3:
                overall_sharpe = overall_metrics.get('overall_sharpe_ratio', 0.0)
                st.markdown(f"""
                <div class='metric-card'>
                    <h3>Overall Sharpe Ratio</h3>
                    <h2>{overall_sharpe:.2f}</h2>
                </div>
                """, unsafe_allow_html=True)

            st.subheader("📊 Overall Portfolio History")
            # Need to aggregate history from all individual portfolio managers
            overall_history_data = []
            for symbol in symbols_in_orchestrator:
                if symbol in st.session_state.orchestrator.portfolio_managers:
                    hist = st.session_state.orchestrator.get_portfolio_history(symbol)
                    # Add symbol to each entry for identification if needed for complex analysis
                    for entry in hist:
                        overall_history_data.append({'timestamp': entry['timestamp'], 'portfolio_value': entry['portfolio_value'], 'symbol': symbol})
            
            if overall_history_data:
                # For overall portfolio history, sum values by timestamp
                df_overall_history = pd.DataFrame(overall_history_data)
                df_overall_history['timestamp'] = pd.to_datetime(df_overall_history['timestamp'])
                df_overall_history = df_overall_history.groupby('timestamp')['portfolio_value'].sum().reset_index()
                df_overall_history = df_overall_history.sort_values('timestamp')

                fig_overall_history = go.Figure()
                fig_overall_history.add_trace(go.Scatter(
                    x=df_overall_history['timestamp'],
                    y=df_overall_history['portfolio_value'],
                    mode='lines',
                    name='Overall Portfolio Value',
                    line=dict(color='#2ecc71', width=3),
                    fill='tozeroy',
                    fillcolor='rgba(46, 204, 113, 0.2)'
                ))
                fig_overall_history.update_layout(
                    title='Overall Portfolio Value Over Time',
                    xaxis_title='Time',
                    yaxis_title='Value ($)',
                    template='plotly_dark',
                    height=400
                )
                st.plotly_chart(fig_overall_history, use_container_width=True)
            else:
                st.info("No overall portfolio history to display yet. Execute trades.")

            st.subheader("📊 Current Holdings")
            all_positions = []
            for symbol in symbols_in_orchestrator:
                if symbol in st.session_state.orchestrator.portfolio_managers:
                    summary = st.session_state.orchestrator.portfolio_managers[symbol].get_portfolio_summary()
                    if summary.get('current_position', 0.0) != 0:
                        all_positions.append({
                            'Symbol': symbol,
                            'Position': summary.get('current_position', 0.0),
                            'Current Value': summary.get('current_value', 0.0)
                        })
            if all_positions:
                positions_df = pd.DataFrame(all_positions)
                st.dataframe(positions_df, use_container_width=True)
            else:
                st.info("No current holdings across all portfolios.")

            st.subheader("📝 Consolidated Trade History")
            # Need to get trade history from all individual portfolio managers and consolidate
            consolidated_trade_history = []
            for symbol in symbols_in_orchestrator:
                if symbol in st.session_state.orchestrator.portfolio_managers:
                    # Assuming trade_history is accessible via env or a dedicated method
                    # For now, we'll try to get it from the environment if available
                    if hasattr(st.session_state.orchestrator.portfolio_managers[symbol].env, 'trade_history'):
                        for trade in st.session_state.orchestrator.portfolio_managers[symbol].env.trade_history:
                            consolidated_trade_history.append({**trade, 'Symbol': symbol}) # Add symbol for clarity
            
            if consolidated_trade_history:
                trades_df = pd.DataFrame(consolidated_trade_history)
                trades_df['timestamp'] = pd.to_datetime(trades_df['timestamp'])
                trades_df = trades_df.sort_values('timestamp', ascending=False).reset_index(drop=True)
                st.dataframe(trades_df, use_container_width=True)
            else:
                st.info("No consolidated trade history yet.")

            st.subheader("Individual Portfolio Performance")
            # Select symbol for individual portfolio view
            portfolio_symbol = st.selectbox("Select Symbol for Individual View", symbols_in_orchestrator, key="portfolio_symbol_individual")

            # The existing individual portfolio display logic will go here, using portfolio_symbol_individual
            portfolio_metrics = st.session_state.orchestrator.get_portfolio_performance(portfolio_symbol)
            portfolio_summary = st.session_state.orchestrator.portfolio_managers[portfolio_symbol].get_portfolio_summary()
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.markdown(f"""
                <div class='metric-card'>
                    <h3>Current Value</h3>
                    <h2>${portfolio_summary.get('current_value', 0.0):,.2f}</h2>
                </div>
                """, unsafe_allow_html=True)
            
            with col2:
                total_return = portfolio_metrics.get('total_return', 0.0)
                color = "#00ff00" if total_return >= 0 else "#ff0000"
                st.markdown(f"""
                <div class='metric-card'>
                    <h3>Total Return</h3>
                    <h2 style='color: {color};'>{total_return:+.2f}%</h2>
                </div>
                """, unsafe_allow_html=True)
            
            with col3:
                profit = portfolio_summary.get('current_value', 0.0) - portfolio_summary.get('initial_capital', 0.0)
                color = "#00ff00" if profit >= 0 else "#ff0000"
                st.markdown(f"""
                <div class='metric-card'>
                    <h3>Total Profit</h3>
                    <h2 style='color: {color};'>${profit:+,.2f}</h2>
                </div>
                """, unsafe_allow_html=True)
            
            with col4:
                sharpe = portfolio_metrics.get('sharpe_ratio', 0.0)
                st.markdown(f"""
                <div class='metric-card'>
                    <h3>Sharpe Ratio</h3>
                    <h2>{sharpe:.2f}</h2>
                </div>
                """, unsafe_allow_html=True)

            # Portfolio history chart
            portfolio_history_individual = st.session_state.orchestrator.get_portfolio_history(portfolio_symbol)
            if len(portfolio_history_individual) > 1:
                df_history_individual = pd.DataFrame(portfolio_history_individual)
                df_history_individual['timestamp'] = pd.to_datetime(df_history_individual['timestamp'])
                
                fig_individual = go.Figure()
                fig_individual.add_trace(go.Scatter(
                    x=df_history_individual['timestamp'],
                    y=df_history_individual['portfolio_value'],
                    mode='lines',
                    name='Portfolio Value',
                    line=dict(color='#2ecc71', width=3),
                    fill='tozeroy',
                    fillcolor='rgba(46, 204, 113, 0.2)'
                ))
                
                fig_individual.update_layout(
                    title=f'Portfolio Value Over Time for {portfolio_symbol}',
                    xaxis_title='Time',
                    yaxis_title='Value ($)',
                    template='plotly_dark',
                    height=400
                )
                st.plotly_chart(fig_individual, use_container_width=True)
            
            # Current positions (individual)
            st.subheader(f"📊 Current Positions for {portfolio_symbol}")
            current_position_individual = st.session_state.orchestrator.portfolio_managers[portfolio_symbol].get_portfolio_summary().get('current_position', 0.0)
            if current_position_individual != 0:
                positions_df_individual = pd.DataFrame({
                    'Symbol': [portfolio_symbol],
                    'Position': [current_position_individual]
                })
                st.dataframe(positions_df_individual, use_container_width=True)
            else:
                st.info("No open positions for this symbol.")
            
            # Trade history (individual)
            st.subheader(f"📝 Trade History for {portfolio_symbol}")
            trade_history_individual = st.session_state.orchestrator.portfolio_managers[portfolio_symbol].env.trade_history
            if trade_history_individual:
                trades_df_individual = pd.DataFrame(trade_history_individual)
                st.dataframe(trades_df_individual, use_container_width=True)
            else:
                st.info("No trades yet for this symbol.")

        else:
            st.info("Initialize the system and train models to view portfolio performance.")
    
    with tab4:
        st.header("System Monitoring")
        
        monitor_symbol = st.selectbox("Symbol", symbols, key="monitor_symbol_tab4") # Changed key
        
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
            
            # Model registry (saved models)
            st.subheader("📦 Model Registry")
            try:
                import os
                # Use orchestrator's model_save_dir
                base_dir = os.path.join(st.session_state.orchestrator.model_save_dir, monitor_symbol)
                if os.path.exists(base_dir):
                    files = os.listdir(base_dir)
                    if files:
                        st.write(f"Models saved for `{monitor_symbol}`:")
                        st.write(sorted(files))
                    else:
                        st.info("No saved models found for this symbol.")
                else:
                    st.info("Model directory not found yet. Train models to save them.")
            except Exception as e:
                st.warning(f"Registry read error: {e}")
    
    with tab5:
        st.header("Continuous Evaluation")
        eval_symbol = st.selectbox("Symbol", symbols, key="eval_symbol")
        evaluator = st.session_state.evaluators.get(eval_symbol)
        if evaluator and evaluator.predictions_history:
            metrics = evaluator.get_current_metrics()
            c1, c2, c3, c4, c5 = st.columns(5)
            with c1:
                st.metric("MAE", f"{metrics.get('mae',0):.6f}")
            with c2:
                st.metric("RMSE", f"{metrics.get('rmse',0):.6f}")
            with c3:
                st.metric("MAPE", f"{metrics.get('mape',0):.2f}%")
            with c4:
                st.metric("Directional Acc.", f"{metrics.get('directional_accuracy',0):.2f}%")
            with c5:
                st.metric("R²", f"{metrics.get('r_squared',0):.3f}")
            
            fig_metrics = create_continuous_metrics_chart(st.session_state.prediction_history)
            if fig_metrics:
                st.plotly_chart(fig_metrics, use_container_width=True)
            
            st.caption("Metrics update once the next actual price is observed after a prediction.")
        else:
            st.info("No evaluation data yet. Generate predictions and refresh later to compare with actuals.")
    
    with tab6:
        st.header("Live Simulation (Walk-Forward)")
        sim_symbol = st.selectbox("Simulation Symbol", symbols, key="sim_symbol")
        sim_speed = st.slider("Tick Interval (seconds)", 1, 10, 2, key="sim_interval")
        
        colA, colB, colC = st.columns(3)
        with colA:
            sim_lookback = st.number_input("Lookback Days", min_value=60, max_value=400, value=120, step=10)
        with colB:
            sim_period_months = st.number_input("Simulation Period (months)", min_value=1, max_value=24, value=6, step=1)
        with colC:
            sim_method_ui = st.selectbox("Ensemble", ["Meta-Learning","Weighted Average","Best Model","Simple Average"], key="sim_method_ui")
        sim_method = {
            "Meta-Learning":"meta_learning",
            "Weighted Average":"weighted_average",
            "Best Model":"best_model",
            "Simple Average":"simple_average"
        }[sim_method_ui]
        st.session_state['sim_method'] = sim_method
        
        start_sim = st.button("▶️ Start Simulation")
        stop_sim = st.button("⏹️ Stop Simulation")
        
        if start_sim:
            try:
                svc = DataIngestionService(symbols)
                end_dt = datetime.now()
                start_dt = end_dt - timedelta(days=int(sim_period_months*30))
                sim_df = svc.fetch_market_data(sim_symbol, start_date=start_dt.strftime('%Y-%m-%d'), end_date=end_dt.strftime('%Y-%m-%d'), interval='1d')
                
                print(f"[DEBUG] Fetched simulation data length: {len(sim_df)}") # DEBUG

                if len(sim_df) < sim_lookback + 5:
                    st.warning("Not enough data for simulation window. Try reducing lookback or increasing period.")
                else:
                    # Auto-train the models up to the simulation start to ensure predictions exist (no leakage)
                    try:
                        train_cutoff_date = (start_dt - timedelta(days=1))
                        train_cutoff_str = train_cutoff_date.strftime('%Y-%m-%d')
                        st.info(f"Training {sim_symbol} models up to {train_cutoff_str} for warm start...")
                        # Use ModelOrchestrator to train
                        train_results = st.session_state.orchestrator.train_all_models(sim_symbol, epochs=15, end_date=train_cutoff_str)
                        print(f"[DEBUG] Warm-start training results: {train_results}") # DEBUG

                        # Also train the portfolio manager with initial data
                        sim_train_df = svc.fetch_market_data(sim_symbol, end_date=train_cutoff_str, interval='1d')
                        if not sim_train_df.empty:
                            prices_train = sim_train_df['close'].values
                            timestamps_train = pd.to_datetime(sim_train_df['date']).tolist()
                            # Mock predictions for initial portfolio manager training if real ones not available
                            predictions_pm_train = np.zeros_like(prices_train)
                            uncertainties_pm_train = np.zeros_like(prices_train)
                            volatilities_pm_train = np.zeros_like(prices_train)
                            regimes_pm_train = np.ones_like(prices_train, dtype=int)

                            st.session_state.orchestrator.portfolio_managers[sim_symbol].train(
                                prices=prices_train,
                                predictions=predictions_pm_train,
                                uncertainties=uncertainties_pm_train,
                                volatilities=volatilities_pm_train,
                                regimes=regimes_pm_train,
                                timestamps=timestamps_train,
                                total_timesteps=1000 # Shorter training for warm start
                            )

                    except Exception as e:
                        st.warning(f"Warm-start training skipped: {e}")
                    st.session_state.simulation = {
                        'running': True,
                        'symbol': sim_symbol,
                        'data': sim_df.reset_index(drop=True),
                        'index': sim_lookback,
                        'interval_sec': int(sim_speed),
                        'last_tick': datetime.now(),
                        'pred_per_model': {},
                        'pred_ensemble': [],
                        'actuals': [],
                        'dates': []
                    }
                    print(f"[DEBUG] Simulation state after initialization: {st.session_state.simulation}") # DEBUG
                    st.success("Simulation started")
            except Exception as e:
                st.error(f"Simulation init failed: {e}")
        
        if stop_sim:
            st.session_state.simulation['running'] = False
            st.info("Simulation stopped")
        
        # Display live chart + portfolio snapshot
        sim_state = st.session_state.simulation
        if sim_state['symbol'] == sim_symbol and sim_state['data'] is not None:
            current_port_metrics = st.session_state.orchestrator.get_portfolio_performance(sim_symbol)
            current_port_summary = st.session_state.orchestrator.portfolio_managers[sim_symbol].get_portfolio_summary()
            
            st.caption(f"Tick every {sim_state['interval_sec']}s | Step {max(0, sim_state['index'] - sim_lookback + 1)}/{max(1, len(sim_state['data']) - sim_lookback - 1)}")
            
            # Slice the prediction and actuals history to match the candlestick chart's date range
            chart_data_start_date = sim_state['data']['date'].iloc[max(0, sim_state['index'] - sim_lookback)]
            
            filtered_dates = []
            filtered_pred_per_model = {m: [] for m in sim_state['pred_per_model'].keys()}
            filtered_pred_ensemble = []
            filtered_actuals = []

            # Find the starting index for our filtered data
            start_filter_idx = 0
            for i, date in enumerate(sim_state['dates']):
                if date >= chart_data_start_date:
                    start_filter_idx = i
                    break
            
            filtered_dates = sim_state['dates'][start_filter_idx:]
            for m in filtered_pred_per_model:
                filtered_pred_per_model[m] = sim_state['pred_per_model'][m][start_filter_idx:]
            filtered_pred_ensemble = sim_state['pred_ensemble'][start_filter_idx:]
            filtered_actuals = sim_state['actuals'][start_filter_idx:]

            fig_live = create_live_multi_model_chart(
                sim_state['data'].iloc[max(0, sim_state['index'] - sim_lookback):sim_state['index'] + 1], # Adjusted slice for candlestick
                filtered_dates,
                filtered_pred_per_model,
                filtered_pred_ensemble,
                filtered_actuals
            )
            st.plotly_chart(fig_live, use_container_width=True)
            # Portfolio mini-dashboard
            c1, c2, c3 = st.columns(3)
            with c1:
                st.metric("Portfolio Value", f"${current_port_summary.get('current_value', 0.0):,.2f}")
            with c2:
                total_sim_return = current_port_metrics.get('total_return', 0.0)
                st.metric("Total Return", f"{total_sim_return:+.2f}%")
            with c3:
                # Max drawdown logic should be within PortfolioManager or a utility
                st.metric("Sharpe Ratio", f"{current_port_metrics.get('sharpe_ratio', 0.0):.2f}")
            
            sim_portfolio_history = st.session_state.orchestrator.get_portfolio_history(sim_symbol)
            if len(sim_portfolio_history) > 1:
                dfh = pd.DataFrame(sim_portfolio_history)
                dfh['timestamp'] = pd.to_datetime(dfh['timestamp'])
                pf = go.Figure()
                pf.add_trace(go.Scatter(x=dfh['timestamp'], y=dfh['portfolio_value'], mode='lines', name='Portfolio',
                                        line=dict(color='#2ecc71', width=2)))
                pf.update_layout(template='plotly_dark', height=250, margin=dict(t=10,b=10))
                st.plotly_chart(pf, use_container_width=True)

# Auto-update simulation loop
if st.session_state.get('simulation', {}).get('running', False):
    sim = st.session_state.simulation
    time_since_last_tick = (datetime.now() - sim['last_tick']).total_seconds()
    
    print(f"[DEBUG_SIM_LOOP] Time since last tick: {time_since_last_tick:.2f}s, Interval: {sim['interval_sec']}s") # DEBUG

    if time_since_last_tick >= sim['interval_sec']:
        print("[DEBUG_SIM] Entering simulation update check.") # DEBUG: Very early print
        try:
            symbol = sim['symbol']
            df = sim['data']
            idx = sim['index']
            if idx + 1 < len(df):
                current_date = pd.to_datetime(df['date'].iloc[idx])
                current_date_str = current_date.strftime('%Y-%m-%d')
                method = st.session_state.get('sim_method', 'meta_learning')
                
                # Get predictions from orchestrator (using data up to current_date)
                print(f"[DEBUG] Attempting to get ensemble prediction for {symbol} with end_date={current_date_str}") # DEBUG
                pred_ensemble_result = st.session_state.orchestrator.predict_ensemble(symbol, method=method, end_date=current_date_str)
                
                print(f"[DEBUG] Simulation step prediction result: {pred_ensemble_result}") # Added print statement
                
                if 'error' not in pred_ensemble_result and 'prediction' in pred_ensemble_result:
                    print(f"[DEBUG] Processing successful prediction result.") # DEBUG
                    # Record individual model predictions (if available)
                    for m, p in pred_ensemble_result.get('individual_predictions', {}).items():
                        if m not in sim['pred_per_model']:
                            sim['pred_per_model'][m] = []
                        sim['pred_per_model'][m].append(float(p))
                    
                    # Record ensemble prediction
                    sim['pred_ensemble'].append(float(pred_ensemble_result['prediction']))
                    sim['dates'].append(current_date)
                    
                    # Get actual returns for the next day
                    close_t = float(df['close'].iloc[idx])
                    close_tp1 = float(df['close'].iloc[idx+1])
                    actual_ret = (close_tp1 - close_t) / close_t
                    sim['actuals'].append(actual_ret)
                    
                    print(f"[DEBUG] Appended pred_ensemble: {sim['pred_ensemble'][-1]}, actual_ret: {actual_ret}") # DEBUG

                    # Update evaluator and orchestrator with actual
                    evaluator = st.session_state.evaluators.get(symbol)
                    if evaluator:
                        evaluator.evaluate_prediction(prediction=sim['pred_ensemble'][-1], actual=actual_ret, timestamp=current_date)
                    # Only update_with_actual if there's a valid actual_ret
                    if not np.isnan(actual_ret) and not np.isinf(actual_ret):
                        st.session_state.orchestrator.update_with_actual(symbol, actual_ret)
                    
                    # Portfolio simulation update
                    current_sim_price = float(df['close'].iloc[idx])
                    # The make_trading_decision internally updates the portfolio state in the orchestrator
                    action_id_sim, target_pos_sim, _ = \
                        st.session_state.orchestrator.make_trading_decision(symbol, current_sim_price)
                    
                    # The portfolio value and history are updated within the orchestrator's PortfolioManager
                    # We just need to refresh the session state for display
                    updated_portfolio_summary_sim = st.session_state.orchestrator.portfolio_managers[symbol].get_portfolio_summary()
                    st.session_state.portfolio_value = updated_portfolio_summary_sim['current_value']
                    st.session_state.portfolio_history = st.session_state.orchestrator.get_portfolio_history(symbol)
                    st.session_state.current_positions[symbol] = updated_portfolio_summary_sim['current_position']

                sim['index'] += 1
            else:
                print(f"[DEBUG] predict_ensemble returned an error or missing 'prediction': {pred_ensemble_result}") # DEBUG
                sim['running'] = False # Stop simulation if prediction fails
        except Exception as e:
            st.error(f"Simulation step error: {e}") # More informative error
        sim['last_tick'] = datetime.now()
    # Always rerun if simulation is running, even if a tick hasn't occurred yet, to keep the app responsive.
    st.rerun()

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666; padding: 1rem;'>
    <p>🚀 Adaptive FinTech Forecasting System | Real-Time Dashboard v2.0</p>
    <p>Continuous Learning • Live Updates • Portfolio Management</p>
</div>
""", unsafe_allow_html=True)


