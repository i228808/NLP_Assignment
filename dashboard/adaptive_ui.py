"""
Adaptive FinTech Dashboard with Continuous Learning UI
Shows real-time model specialization, online updates, and adaptive weights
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

from services.data_pipeline import DataPipeline
from services.adaptive_training import ContinuousLearningEngine, ModelSpecialization
from services.portfolio_manager import PortfolioManager
from services.data_ingestion import DataIngestionService

# Page config
st.set_page_config(
    page_title="Adaptive FinTech - Continuous Learning",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.8rem;
        font-weight: bold;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        padding: 1rem 0;
        animation: pulse 2s infinite;
    }
    
    @keyframes pulse {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.8; }
    }
    
    .specialist-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 0.8rem;
        color: white;
        margin: 0.5rem 0;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        transition: transform 0.2s;
    }
    
    .specialist-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 6px 12px rgba(0,0,0,0.15);
    }
    
    .learning-badge {
        background-color: #10b981;
        color: white;
        padding: 0.3rem 0.8rem;
        border-radius: 1rem;
        font-size: 0.85rem;
        font-weight: bold;
        display: inline-block;
        animation: glow 1.5s infinite;
    }
    
    @keyframes glow {
        0%, 100% { box-shadow: 0 0 5px #10b981; }
        50% { box-shadow: 0 0 20px #10b981; }
    }
    
    .metric-box {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        padding: 1.5rem;
        border-radius: 1rem;
        color: white;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    
    .update-log {
        background-color: #1e1e1e;
        color: #00ff00;
        padding: 1rem;
        border-radius: 0.5rem;
        font-family: 'Courier New', monospace;
        font-size: 0.9rem;
        max-height: 300px;
        overflow-y: auto;
    }
    
    .regime-indicator {
        display: inline-block;
        width: 12px;
        height: 12px;
        border-radius: 50%;
        margin-right: 0.5rem;
    }
    
    .volatile { background-color: #ef5350; }
    .trending { background-color: #66bb6a; }
    .stable { background-color: #42a5f5; }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'data_pipeline' not in st.session_state:
    st.session_state.data_pipeline = None
if 'learning_engine' not in st.session_state:
    st.session_state.learning_engine = None
if 'portfolio_manager' not in st.session_state:
    st.session_state.portfolio_manager = None
if 'portfolio_value' not in st.session_state:
    st.session_state.portfolio_value = 10000.0
if 'update_log' not in st.session_state:
    st.session_state.update_log = []
if 'training_history' not in st.session_state:
    st.session_state.training_history = {}
if 'online_updates_count' not in st.session_state:
    st.session_state.online_updates_count = {}


def log_update(message):
    """Add message to update log"""
    timestamp = datetime.now().strftime("%H:%M:%S")
    st.session_state.update_log.append(f"[{timestamp}] {message}")
    if len(st.session_state.update_log) > 50:
        st.session_state.update_log.pop(0)


def create_specialization_display():
    """Display model specializations"""
    st.subheader("🎯 Model Specializations")
    
    specs = ModelSpecialization.SPECIALIZATIONS
    
    for model_name, spec in specs.items():
        regime_class = spec['regime'].lower() if spec['regime'] != 'all' else 'stable'
        
        st.markdown(f"""
        <div class='specialist-card'>
            <h4>🤖 {model_name}</h4>
            <p style='margin: 0.3rem 0;'><strong>Purpose:</strong> {spec['description']}</p>
            <p style='margin: 0.3rem 0;'>
                <span class='regime-indicator {regime_class}'></span>
                <strong>Best Regime:</strong> {spec['regime']} | 
                <strong>Horizon:</strong> {spec['horizon']}d | 
                <strong>Epochs:</strong> {spec['epochs']}
            </p>
            <p style='margin: 0.3rem 0;'>
                <strong>Updates:</strong> {spec['update_frequency']} | 
                <strong>Lookback:</strong> {spec['lookback']} days
            </p>
        </div>
        """, unsafe_allow_html=True)


def create_training_progress_chart(model_name, history):
    """Create training progress visualization"""
    if not history:
        return None
    
    epochs = list(range(len(history)))
    losses = history
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=epochs,
        y=losses,
        mode='lines+markers',
        name='Training Loss',
        line=dict(color='#667eea', width=2),
        fill='tozeroy',
        fillcolor='rgba(102, 126, 234, 0.2)'
    ))
    
    fig.update_layout(
        title=f'{model_name} Training Progress',
        xaxis_title='Epoch',
        yaxis_title='Loss',
        template='plotly_dark',
        height=300,
        showlegend=False
    )
    
    return fig


def create_adaptive_weights_chart(weights):
    """Create real-time adaptive weights visualization"""
    models = list(weights.keys())
    weight_values = list(weights.values())
    
    # Color by weight
    colors = ['#2ecc71' if w == max(weight_values) else '#3498db' for w in weight_values]
    
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        x=models,
        y=weight_values,
        marker_color=colors,
        text=[f'{w:.3f}' for w in weight_values],
        textposition='outside',
        hovertemplate='<b>%{x}</b><br>Weight: %{y:.3f}<extra></extra>'
    ))
    
    fig.update_layout(
        title='🎯 Adaptive Ensemble Weights (Real-Time)',
        xaxis_title='Model',
        yaxis_title='Weight',
        template='plotly_dark',
        height=350,
        yaxis=dict(range=[0, max(weight_values) * 1.2])
    )
    
    return fig


def create_continuous_learning_metrics(engine):
    """Display continuous learning statistics"""
    col1, col2, col3, col4 = st.columns(4)
    
    total_updates = sum(st.session_state.online_updates_count.values())
    
    with col1:
        st.markdown(f"""
        <div class='metric-box'>
            <h3>Online Updates</h3>
            <h1>{total_updates}</h1>
            <span class='learning-badge'>🔄 CONTINUOUS</span>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        trained_models = sum(1 for m in engine.models.values() if m.is_trained)
        st.markdown(f"""
        <div class='metric-box'>
            <h3>Active Models</h3>
            <h1>{trained_models}/5</h1>
            <span class='learning-badge'>✅ READY</span>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        # Check if any model needs retraining
        needs_retrain = sum(1 for m in engine.models.keys() if engine.should_retrain(m))
        st.markdown(f"""
        <div class='metric-box'>
            <h3>Pending Retraining</h3>
            <h1>{needs_retrain}</h1>
            <span class='learning-badge'>⏰ SCHEDULED</span>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        # Average performance
        all_errors = []
        for errors in engine.performance_windows.values():
            if errors:
                all_errors.extend(list(errors))
        avg_mae = np.mean(all_errors) if all_errors else 0
        
        st.markdown(f"""
        <div class='metric-box'>
            <h3>Avg MAE</h3>
            <h1>{avg_mae:.4f}</h1>
            <span class='learning-badge'>📊 {avg_mae*100:.2f}%</span>
        </div>
        """, unsafe_allow_html=True)


def create_performance_timeline(engine):
    """Create performance timeline for all models"""
    fig = go.Figure()
    
    for model_name, errors in engine.performance_windows.items():
        if errors:
            x = list(range(len(errors)))
            y = list(errors)
            
            fig.add_trace(go.Scatter(
                x=x,
                y=y,
                mode='lines',
                name=model_name,
                line=dict(width=2)
            ))
    
    fig.update_layout(
        title='📈 Model Performance Over Time (MAE)',
        xaxis_title='Prediction Number',
        yaxis_title='MAE',
        template='plotly_dark',
        height=400,
        hovermode='x unified'
    )
    
    return fig


def create_candlestick_with_predictions(df, predictions_dict, symbol):
    """Candlestick with multi-model predictions"""
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        subplot_titles=(f'{symbol} Price with Model Predictions', 'Prediction Spread'),
        row_heights=[0.7, 0.3]
    )
    
    # Candlestick
    fig.add_trace(
        go.Candlestick(
            x=df['date'],
            open=df['open'],
            high=df['high'],
            low=df['low'],
            close=df['close'],
            name='Actual',
            increasing_line_color='#26a69a',
            decreasing_line_color='#ef5350'
        ),
        row=1, col=1
    )
    
    # Add each model's predictions
    colors = ['#ff6b6b', '#4ecdc4', '#45b7d1', '#f7dc6f', '#bb8fce']
    for idx, (model_name, pred_data) in enumerate(predictions_dict.items()):
        if pred_data:
            fig.add_trace(
                go.Scatter(
                    x=df['date'].iloc[-len(pred_data):],
                    y=pred_data,
                    mode='lines+markers',
                    name=model_name,
                    line=dict(color=colors[idx % len(colors)], width=2, dash='dash'),
                    marker=dict(size=6)
                ),
                row=1, col=1
            )
    
    # Prediction spread (show disagreement)
    if predictions_dict:
        pred_values = np.array(list(predictions_dict.values()))
        spread = np.std(pred_values, axis=0) if len(pred_values) > 1 else np.zeros(len(pred_values[0]))
        
        fig.add_trace(
            go.Bar(
                x=df['date'].iloc[-len(spread):],
                y=spread,
                name='Model Disagreement',
                marker_color='#e74c3c',
                showlegend=False
            ),
            row=2, col=1
        )
    
    fig.update_layout(
        height=700,
        template='plotly_dark',
        xaxis_rangeslider_visible=False,
        hovermode='x unified',
        showlegend=True
    )
    
    fig.update_xaxes(title_text="Date", row=2, col=1)
    fig.update_yaxes(title_text="Price ($)", row=1, col=1)
    fig.update_yaxes(title_text="Std Dev", row=2, col=1)
    
    return fig


# Main App
st.markdown('<div class="main-header">🧠 Adaptive FinTech - Continuous Learning System</div>', unsafe_allow_html=True)
st.markdown("""
<div style='text-align: center; font-size: 1.1rem; color: #666; margin-bottom: 2rem;'>
    <strong>Real-Time Model Specialization • Online Updates • Adaptive Ensemble • Portfolio Management</strong>
</div>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.header("⚙️ System Control")
    
    # Initialize
    st.subheader("1️⃣ Initialize System")
    symbols_input = st.text_input("Symbols", value="AAPL", help="Comma-separated symbols")
    symbols = [s.strip().upper() for s in symbols_input.split(",") if s.strip()]
    
    if st.button("🚀 Initialize Adaptive System", type="primary"):
        with st.spinner("Initializing adaptive learning system..."):
            try:
                st.session_state.data_pipeline = DataPipeline(symbols)
                st.session_state.learning_engine = ContinuousLearningEngine(
                    symbols,
                    st.session_state.data_pipeline
                )
                st.session_state.portfolio_manager = PortfolioManager(
                    initial_capital=st.session_state.portfolio_value
                )
                log_update("✅ Adaptive system initialized")
                log_update(f"📊 Loaded {len(symbols)} symbols")
                log_update("🤖 5 specialized models ready")
                st.success("✅ System ready!")
                st.rerun()
            except Exception as e:
                st.error(f"❌ Error: {e}")
    
    st.markdown("---")
    
    # Training
    if st.session_state.learning_engine is not None:
        st.subheader("2️⃣ Train Specialists")
        
        training_symbol = st.selectbox("Symbol", symbols, key="train_symbol")
        model_to_train = st.selectbox(
            "Model",
            ['ALL', 'LSTM', 'Transformer', 'GRU', 'Prophet', 'ARIMA']
        )
        
        if st.button("🔧 Train Model(s)", type="primary"):
            with st.spinner(f"Training {model_to_train}..."):
                try:
                    engine = st.session_state.learning_engine
                    
                    models_to_train = ['LSTM', 'Transformer', 'GRU'] if model_to_train == 'ALL' else [model_to_train]
                    
                    for model_name in models_to_train:
                        log_update(f"🔧 Training {model_name}...")
                        result = engine.train_specialized_model(model_name, training_symbol)
                        
                        if result.get('status') == 'success':
                            mae = result.get('mae', 0)
                            log_update(f"✅ {model_name}: MAE = {mae:.6f}")
                            st.success(f"✅ {model_name} trained! MAE: {mae:.6f}")
                        else:
                            log_update(f"❌ {model_name} failed")
                            st.warning(f"⚠️ {model_name} training incomplete")
                    
                    st.rerun()
                except Exception as e:
                    st.error(f"❌ Error: {e}")
    
    st.markdown("---")
    
    # Continuous learning controls
    if st.session_state.learning_engine is not None:
        st.subheader("3️⃣ Continuous Learning")
        
        # Initialize auto-update state
        if 'auto_update_enabled' not in st.session_state:
            st.session_state.auto_update_enabled = False
        if 'last_auto_update' not in st.session_state:
            st.session_state.last_auto_update = datetime.now()
        if 'auto_update_interval' not in st.session_state:
            st.session_state.auto_update_interval = 60  # seconds
        
        auto_update = st.checkbox(
            "🔄 Auto Online Updates", 
            value=st.session_state.auto_update_enabled,
            help="Automatically update models with new data every minute"
        )
        
        # Update state
        st.session_state.auto_update_enabled = auto_update
        
        # Auto-update interval slider
        if auto_update:
            st.session_state.auto_update_interval = st.slider(
                "Update Interval (seconds)", 
                30, 300, 60,
                help="How often to trigger online updates"
            )
            
            # Show countdown
            time_since_last = (datetime.now() - st.session_state.last_auto_update).seconds
            time_remaining = max(0, st.session_state.auto_update_interval - time_since_last)
            
            st.markdown(f"""
            <div class='learning-badge'>
                🔄 AUTO-UPDATE ACTIVE - Next update in {time_remaining}s
            </div>
            """, unsafe_allow_html=True)
        
        if st.button("📡 Trigger Online Update (Manual)"):
            with st.spinner("Performing online update..."):
                try:
                    engine = st.session_state.learning_engine
                    
                    # Simulate new data
                    new_data = pd.DataFrame({
                        'date': [datetime.now()],
                        'open': [150.0],
                        'high': [152.0],
                        'low': [149.0],
                        'close': [151.0],
                        'volume': [1000000],
                        'returns': [0.01],
                        'target_return_1': [0.005],
                        'target_return_5': [0.01],
                        'sma_20': [150.5],
                        'rsi': [55.0],
                        'macd': [0.5]
                    })
                    
                    for model_name in ['LSTM', 'Transformer', 'GRU']:
                        result = engine.online_update(model_name, symbols[0], new_data)
                        
                        if result['status'] == 'success':
                            count = st.session_state.online_updates_count.get(model_name, 0) + 1
                            st.session_state.online_updates_count[model_name] = count
                            log_update(f"🔄 {model_name} updated online (#{count})")
                    
                    st.success("✅ Online update complete!")
                    st.rerun()
                except Exception as e:
                    st.error(f"❌ Error: {e}")

# Main content
if st.session_state.learning_engine is None:
    st.info("👈 Initialize the adaptive system using the sidebar")
    
    # Show model specializations
    st.markdown("## 🎯 Model Specialization Overview")
    create_specialization_display()
    
    st.markdown("## 📚 System Capabilities")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        ### 🔄 Continuous Learning
        - **Online Updates**: Models update incrementally with new data
        - **Experience Replay**: Maintains buffer of recent patterns
        - **Adaptive Retraining**: Triggered by performance degradation
        - **Drift Detection**: Automatic detection of market changes
        
        ### 🎯 Model Specialization
        - **LSTM**: Short-term volatile markets (100 epochs)
        - **Transformer**: Trending markets with sentiment (80 epochs)
        - **GRU**: Mid-term stable trends (120 epochs)
        - **Prophet**: Long-term seasonality (50 epochs)
        - **ARIMA**: Volatility forecasting (30 epochs)
        """)
    
    with col2:
        st.markdown("""
        ### ⚖️ Adaptive Ensemble
        - **Dynamic Weights**: Adjust based on recent performance
        - **Regime-Aware**: Select best model for current conditions
        - **Robustness**: Combine specialists for reliability
        - **Real-Time**: Weights update continuously
        
        ### 💼 Portfolio Management
        - **RL-Based Trading**: PPO agent learns optimal strategies
        - **Risk Management**: Position sizing and stop-loss
        - **Performance Tracking**: Returns, Sharpe ratio, metrics
        - **Auto-Trading**: Automated execution based on predictions
        """)

else:
    # Create tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🎯 Specialization",
        "📈 Live Predictions", 
        "🔄 Continuous Learning",
        "💼 Portfolio",
        "📊 System Monitor"
    ])
    
    with tab1:
        st.header("Model Specialization & Configuration")
        
        create_specialization_display()
        
        st.markdown("---")
        st.subheader("📊 Current Model Status")
        
        engine = st.session_state.learning_engine
        
        status_data = []
        for model_name, model in engine.models.items():
            spec = ModelSpecialization.SPECIALIZATIONS[model_name]
            recent_errors = list(engine.performance_windows[model_name])
            recent_mae = np.mean(recent_errors[-10:]) if recent_errors else 0
            
            status_data.append({
                'Model': model_name,
                'Trained': '✅' if model.is_trained else '❌',
                'Horizon': f"{spec['horizon']}d",
                'Regime': spec['regime'],
                'Epochs': spec['epochs'],
                'Recent MAE': f"{recent_mae:.6f}",
                'Online Updates': st.session_state.online_updates_count.get(model_name, 0)
            })
        
        st.dataframe(pd.DataFrame(status_data), use_container_width=True)
    
    with tab2:
        st.header("Live Predictions with Adaptive Ensemble")
        
        engine = st.session_state.learning_engine
        pred_symbol = st.selectbox("Symbol", symbols, key="pred_symbol")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.subheader("🎯 Ensemble Method")
            ensemble_method = st.radio(
                "Select method",
                ["Adaptive Weights", "Regime-Based", "Equal Weights"],
                horizontal=True
            )
        
        with col2:
            st.subheader("📊 Current Regime")
            # Detect regime (simplified for demo)
            regime = st.selectbox("Market Regime", ["volatile", "trending", "stable"])
        
        if st.button("🎯 Generate Prediction", type="primary"):
            with st.spinner("Generating predictions from all specialists..."):
                try:
                    # Get predictions from each trained model
                    predictions = {}
                    
                    data = st.session_state.data_pipeline.get_inference_data(pred_symbol)
                    features = st.session_state.data_pipeline.get_feature_names(data)
                    data = data.replace([np.inf, -np.inf], np.nan)
                    data[features] = data[features].fillna(0)
                    X = data[features].values
                    
                    for model_name, model in engine.models.items():
                        if model.is_trained and model_name in ['LSTM', 'Transformer', 'GRU']:
                            try:
                                pred, _ = model.predict(X)
                                mask = pred != 0
                                if mask.sum() > 0:
                                    predictions[model_name] = pred[mask][-1]
                            except:
                                pass
                    
                    if predictions:
                        # Calculate ensemble
                        if ensemble_method == "Adaptive Weights":
                            weights = engine.adaptive_ensemble_weights(pred_symbol)
                        elif ensemble_method == "Regime-Based":
                            best_model = engine.get_best_model_for_regime(regime)
                            weights = {m: 1.0 if m == best_model else 0.0 for m in predictions.keys()}
                        else:
                            weights = {m: 1.0/len(predictions) for m in predictions.keys()}
                        
                        # Normalize weights
                        total = sum(weights.values())
                        if total > 0:
                            weights = {k: v/total for k, v in weights.items()}
                        
                        final_pred = sum(predictions[m] * weights.get(m, 0) for m in predictions.keys())
                        
                        # Display results
                        st.success(f"✅ Ensemble Prediction: {final_pred*100:.2f}% return")
                        
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            st.subheader("📊 Individual Predictions")
                            pred_df = pd.DataFrame([
                                {'Model': m, 'Prediction': f"{p*100:.2f}%", 'Weight': f"{weights.get(m,0)*100:.1f}%"}
                                for m, p in predictions.items()
                            ])
                            st.dataframe(pred_df, use_container_width=True)
                        
                        with col2:
                            st.subheader("⚖️ Adaptive Weights")
                            fig = create_adaptive_weights_chart(weights)
                            st.plotly_chart(fig, use_container_width=True)
                        
                        log_update(f"🎯 Prediction: {final_pred*100:.2f}%")
                        log_update(f"📊 Method: {ensemble_method}")
                    else:
                        st.warning("No trained models available for prediction")
                
                except Exception as e:
                    st.error(f"❌ Error: {e}")
                    import traceback
                    st.code(traceback.format_exc())
    
    with tab3:
        st.header("Continuous Learning Dashboard")
        
        engine = st.session_state.learning_engine
        
        # Metrics
        create_continuous_learning_metrics(engine)
        
        st.markdown("---")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📈 Performance Timeline")
            fig = create_performance_timeline(engine)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.subheader("🔄 Update Log")
            log_html = "<div class='update-log'>"
            for msg in reversed(st.session_state.update_log[-20:]):
                log_html += f"<div>{msg}</div>"
            log_html += "</div>"
            st.markdown(log_html, unsafe_allow_html=True)
        
        st.markdown("---")
        st.subheader("⚖️ Current Adaptive Weights")
        
        weights = engine.adaptive_ensemble_weights(symbols[0])
        fig = create_adaptive_weights_chart(weights)
        st.plotly_chart(fig, use_container_width=True)
    
    with tab4:
        st.header("Portfolio Management")
        
        st.markdown("### 💰 Current Portfolio")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Portfolio Value", f"${st.session_state.portfolio_value:,.2f}")
        
        with col2:
            returns = ((st.session_state.portfolio_value - 10000) / 10000) * 100
            st.metric("Total Return", f"{returns:+.2f}%")
        
        with col3:
            profit = st.session_state.portfolio_value - 10000
            st.metric("Profit/Loss", f"${profit:+,.2f}")
        
        st.markdown("---")
        st.subheader("🤖 RL Trading Agent")
        
        if st.button("🎯 Get Trading Recommendation"):
            try:
                if st.session_state.portfolio_manager:
                    # Get prediction
                    engine = st.session_state.learning_engine
                    predictions = {}
                    
                    for model_name, model in engine.models.items():
                        if model.is_trained and model_name in ['LSTM', 'Transformer', 'GRU']:
                            try:
                                data = st.session_state.data_pipeline.get_inference_data(symbols[0])
                                features = st.session_state.data_pipeline.get_feature_names(data)
                                data = data.replace([np.inf, -np.inf], np.nan)
                                data[features] = data[features].fillna(0)
                                X = data[features].values
                                
                                pred, _ = model.predict(X)
                                mask = pred != 0
                                if mask.sum() > 0:
                                    predictions[model_name] = pred[mask][-1]
                            except:
                                pass
                    
                    if predictions:
                        pred_value = np.mean(list(predictions.values()))
                        uncertainty = np.std(list(predictions.values()))
                        
                        action, position = st.session_state.portfolio_manager.get_action(
                            portfolio_value=st.session_state.portfolio_value,
                            position=0.0,
                            prediction=pred_value,
                            uncertainty=uncertainty,
                            volatility=0.02,
                            regime=0
                        )
                        
                        actions = ['Strong Sell', 'Sell', 'Hold', 'Buy', 'Strong Buy']
                        colors = ['#e74c3c', '#ff6b6b', '#95a5a6', '#52c41a', '#2ecc71']
                        
                        st.markdown(f"""
                        <div style='background-color: {colors[action]}; padding: 2rem; 
                                    border-radius: 1rem; text-align: center; margin: 1rem 0;'>
                            <h2 style='color: white; margin: 0;'>🎯 {actions[action]}</h2>
                            <h3 style='color: white; margin-top: 0.5rem;'>Target Position: {position:.2f}</h3>
                        </div>
                        """, unsafe_allow_html=True)
                        
                        log_update(f"🤖 RL Recommendation: {actions[action]}")
            except Exception as e:
                st.error(f"Error: {e}")
    
    with tab5:
        st.header("System Monitoring")
        
        engine = st.session_state.learning_engine
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("🤖 Model Health")
            
            for model_name, model in engine.models.items():
                health = "✅ Healthy" if model.is_trained else "❌ Not Trained"
                updates = st.session_state.online_updates_count.get(model_name, 0)
                
                st.markdown(f"""
                <div class='specialist-card'>
                    <strong>{model_name}</strong>: {health}<br>
                    Online Updates: {updates}
                </div>
                """, unsafe_allow_html=True)
        
        with col2:
            st.subheader("📊 Performance Statistics")
            
            for model_name in engine.models.keys():
                errors = list(engine.performance_windows[model_name])
                if errors:
                    recent_mae = np.mean(errors[-10:])
                    all_mae = np.mean(errors)
                    
                    trend = "📈 Improving" if recent_mae < all_mae else "📉 Degrading"
                    
                    st.markdown(f"""
                    **{model_name}**  
                    Recent MAE: {recent_mae:.6f}  
                    Overall MAE: {all_mae:.6f}  
                    Trend: {trend}
                    """)
                    st.progress(min(1.0, recent_mae / 0.05))

# Auto-update logic (runs at the end of every render)
if (st.session_state.learning_engine is not None and 
    st.session_state.get('auto_update_enabled', False)):
    
    time_since_last = (datetime.now() - st.session_state.last_auto_update).seconds
    
    # Check if it's time for an update
    if time_since_last >= st.session_state.auto_update_interval:
        try:
            engine = st.session_state.learning_engine
            
            # Fetch real market data
            data_service = DataIngestionService()
            
            for symbol in symbols:
                # Get latest data
                try:
                    market_data = data_service.fetch_market_data(symbol, period='1d')
                    
                    if not market_data.empty:
                        # Prepare new data
                        latest = market_data.iloc[-1:]
                        new_data = pd.DataFrame({
                            'date': [latest['date'].values[0]],
                            'open': [latest['open'].values[0]],
                            'high': [latest['high'].values[0]],
                            'low': [latest['low'].values[0]],
                            'close': [latest['close'].values[0]],
                            'volume': [latest['volume'].values[0]],
                            'returns': [latest.get('returns', [0.0]).values[0]],
                            'target_return_1': [0.0],  # Will be calculated
                            'target_return_5': [0.0],
                            'sma_20': [latest.get('sma_20', [0.0]).values[0] if 'sma_20' in latest else 0.0],
                            'rsi': [50.0],  # Default
                            'macd': [0.0]   # Default
                        })
                        
                        # Online update for each model
                        for model_name in ['LSTM', 'Transformer', 'GRU']:
                            result = engine.online_update(model_name, symbol, new_data)
                            
                            if result['status'] == 'success':
                                count = st.session_state.online_updates_count.get(model_name, 0) + 1
                                st.session_state.online_updates_count[model_name] = count
                                log_update(f"🔄 AUTO: {model_name} updated (#{count})")
                
                except Exception as e:
                    log_update(f"⚠️ AUTO: Error updating {symbol}: {str(e)[:50]}")
            
            # Update last update time
            st.session_state.last_auto_update = datetime.now()
            log_update(f"✅ AUTO: Update cycle complete")
            
        except Exception as e:
            log_update(f"❌ AUTO: Update failed: {str(e)[:50]}")
        
        # Rerun to update UI
        time.sleep(1)  # Brief pause
        st.rerun()
    
    # If not time yet, schedule next check
    elif time_since_last < st.session_state.auto_update_interval:
        # Use st.empty() to create a placeholder for auto-refresh
        time.sleep(2)  # Check every 2 seconds
        st.rerun()

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666; padding: 1rem;'>
    <p>🧠 Adaptive FinTech - Continuous Learning System v2.0</p>
    <p><strong>Real-Time Model Specialization • Online Updates • Adaptive Ensemble</strong></p>
</div>
""", unsafe_allow_html=True)

