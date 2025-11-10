"""
Interactive Dashboard for Adaptive FinTech Forecasting
Real-time visualization with Plotly and Streamlit
"""
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from services.model_orchestrator import ModelOrchestrator
from services.portfolio_manager import PortfolioManager

# Page config
st.set_page_config(
    page_title="Adaptive FinTech Forecasting",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        padding: 1rem 0;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .success-box {
        background-color: #d4edda;
        border-left: 4px solid #28a745;
        padding: 1rem;
        margin: 1rem 0;
    }
    .warning-box {
        background-color: #fff3cd;
        border-left: 4px solid #ffc107;
        padding: 1rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'orchestrator' not in st.session_state:
    st.session_state.orchestrator = None
if 'portfolio_manager' not in st.session_state:
    st.session_state.portfolio_manager = None
if 'training_complete' not in st.session_state:
    st.session_state.training_complete = False
if 'prediction_history' not in st.session_state:
    st.session_state.prediction_history = []


def create_candlestick_with_predictions(df, predictions=None, symbol="Stock"):
    """Create candlestick chart with predictions overlay"""
    fig = go.Figure()
    
    # Candlestick
    fig.add_trace(go.Candlestick(
        x=df['date'],
        open=df['open'],
        high=df['high'],
        low=df['low'],
        close=df['close'],
        name='Actual Price',
        increasing_line_color='#26a69a',
        decreasing_line_color='#ef5350'
    ))
    
    # Add predictions if available
    if predictions is not None and len(predictions) > 0:
        pred_dates = df['date'].iloc[-len(predictions):]
        fig.add_trace(go.Scatter(
            x=pred_dates,
            y=predictions,
            mode='lines+markers',
            name='Predictions',
            line=dict(color='#ff6b6b', width=2, dash='dash'),
            marker=dict(size=6)
        ))
    
    fig.update_layout(
        title=f'{symbol} Price with Predictions',
        xaxis_title='Date',
        yaxis_title='Price ($)',
        template='plotly_white',
        height=500,
        xaxis_rangeslider_visible=False,
        hovermode='x unified'
    )
    
    return fig


def create_model_comparison_chart(individual_predictions, weights):
    """Create bar chart comparing model predictions"""
    models = list(individual_predictions.keys())
    predictions = list(individual_predictions.values())
    weights_list = [weights.get(m, 0) for m in models]
    
    fig = go.Figure()
    
    # Predictions
    fig.add_trace(go.Bar(
        x=models,
        y=predictions,
        name='Prediction',
        marker_color='#1f77b4',
        text=[f'{p:.4f}' for p in predictions],
        textposition='outside'
    ))
    
    # Weights (secondary axis)
    fig.add_trace(go.Scatter(
        x=models,
        y=weights_list,
        name='Weight',
        yaxis='y2',
        mode='lines+markers',
        marker=dict(size=10, color='#ff7f0e'),
        line=dict(width=2)
    ))
    
    fig.update_layout(
        title='Individual Model Predictions & Weights',
        xaxis_title='Model',
        yaxis_title='Prediction',
        yaxis2=dict(
            title='Weight',
            overlaying='y',
            side='right',
            range=[0, 1]
        ),
        template='plotly_white',
        height=400,
        hovermode='x unified'
    )
    
    return fig


def create_portfolio_chart(trade_history):
    """Create portfolio value timeline"""
    if not trade_history:
        return None
    
    df = pd.DataFrame(trade_history)
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=df['step'],
        y=df['portfolio_value'],
        mode='lines',
        name='Portfolio Value',
        line=dict(color='#2ecc71', width=2),
        fill='tozeroy',
        fillcolor='rgba(46, 204, 113, 0.1)'
    ))
    
    fig.update_layout(
        title='Portfolio Value Over Time',
        xaxis_title='Time Step',
        yaxis_title='Portfolio Value ($)',
        template='plotly_white',
        height=400
    )
    
    return fig


def create_drift_detection_chart(drift_stats):
    """Create drift detection visualization"""
    if not drift_stats or 'detectors' not in drift_stats:
        return None
    
    detectors = list(drift_stats['detectors'].keys())
    drift_counts = [drift_stats['detectors'][d].get('drift_count', 0) for d in detectors]
    
    fig = go.Figure(data=[
        go.Bar(
            x=detectors,
            y=drift_counts,
            marker_color='#e74c3c',
            text=drift_counts,
            textposition='outside'
        )
    ])
    
    fig.update_layout(
        title='Concept Drift Detection by Algorithm',
        xaxis_title='Detector',
        yaxis_title='Drift Count',
        template='plotly_white',
        height=300
    )
    
    return fig


# Main App
st.markdown('<div class="main-header">📈 Adaptive FinTech Forecasting System</div>', unsafe_allow_html=True)
st.markdown("---")

# Sidebar
with st.sidebar:
    st.header("⚙️ Configuration")
    
    # System initialization
    st.subheader("1. Initialize System")
    symbols_input = st.text_input(
        "Stock Symbols (comma-separated)",
        value="AAPL,MSFT,GOOGL",
        help="Enter stock symbols separated by commas"
    )
    symbols = [s.strip().upper() for s in symbols_input.split(",") if s.strip()]
    
    horizon = st.slider("Forecast Horizon (days)", 1, 30, 5)
    enable_drift = st.checkbox("Enable Drift Detection", value=True)
    enable_meta = st.checkbox("Enable Meta-Learning", value=True)
    
    if st.button("🚀 Initialize System", type="primary"):
        with st.spinner("Initializing system..."):
            try:
                st.session_state.orchestrator = ModelOrchestrator(
                    symbols=symbols,
                    horizon=horizon,
                    enable_drift_detection=enable_drift,
                    enable_meta_learning=enable_meta
                )
                st.session_state.training_complete = False
                st.success(f"✅ System initialized for {len(symbols)} symbols!")
            except Exception as e:
                st.error(f"❌ Initialization failed: {e}")
    
    st.markdown("---")
    
    # Training
    if st.session_state.orchestrator is not None:
        st.subheader("2. Train Models")
        selected_symbol = st.selectbox("Select Symbol", symbols)
        epochs = st.slider("Training Epochs", 10, 100, 20)
        batch_size = st.selectbox("Batch Size", [16, 32, 64], index=1)
        
        if st.button("🔧 Train Models", type="primary"):
            with st.spinner(f"Training models for {selected_symbol}..."):
                try:
                    results = st.session_state.orchestrator.train_all_models(
                        selected_symbol,
                        epochs=epochs,
                        batch_size=batch_size
                    )
                    st.session_state.training_complete = True
                    successful = sum(1 for r in results.values() if r.get('status') == 'success')
                    st.success(f"✅ Trained {successful}/{len(results)} models!")
                except Exception as e:
                    st.error(f"❌ Training failed: {e}")

# Main content
if st.session_state.orchestrator is None:
    st.info("👈 Please initialize the system using the sidebar")
    st.markdown("""
    ### 🎯 Getting Started
    
    1. **Initialize System**: Enter stock symbols and configure settings in the sidebar
    2. **Train Models**: Select a symbol and train the ensemble models
    3. **Make Predictions**: Get real-time predictions with confidence intervals
    4. **Monitor Performance**: Track model performance and drift detection
    
    ### 🚀 Key Features
    
    - **Multi-Model Ensemble**: LSTM, GRU, Transformer, Prophet, ARIMA
    - **Meta-Learning**: Intelligent model selection based on market conditions
    - **Drift Detection**: Automatic detection of concept drift
    - **Portfolio Management**: RL-based trading recommendations
    - **Real-Time Visualization**: Interactive charts and metrics
    """)
else:
    # Create tabs
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Predictions", "🎯 Model Performance", "💼 Portfolio", "🔍 System Status"])
    
    with tab1:
        st.header("Real-Time Predictions")
        
        if not st.session_state.training_complete:
            st.warning("⚠️ Please train models first using the sidebar")
        else:
            col1, col2 = st.columns([2, 1])
            
            with col1:
                symbol_to_predict = st.selectbox("Select Symbol for Prediction", symbols, key="predict_symbol")
                ensemble_method = st.selectbox(
                    "Ensemble Method",
                    ["simple_average", "weighted_average", "best_model"],
                    index=1
                )
            
            with col2:
                st.markdown("### Ensemble Methods")
                st.markdown("""
                - **Simple Average**: Equal weights
                - **Weighted Average**: By uncertainty
                - **Best Model**: Top performer
                """)
            
            if st.button("🎯 Generate Prediction", type="primary"):
                with st.spinner("Generating prediction..."):
                    try:
                        prediction = st.session_state.orchestrator.predict_ensemble(
                            symbol_to_predict,
                            method=ensemble_method
                        )
                        
                        if 'error' not in prediction:
                            # Store in history
                            st.session_state.prediction_history.append({
                                'timestamp': datetime.now(),
                                'symbol': symbol_to_predict,
                                'prediction': prediction['prediction'],
                                'uncertainty': prediction['uncertainty']
                            })
                            
                            # Display metrics
                            col1, col2, col3, col4 = st.columns(4)
                            
                            with col1:
                                st.metric(
                                    "Prediction",
                                    f"{prediction['prediction']:.4f}",
                                    delta=None
                                )
                            
                            with col2:
                                st.metric(
                                    "Uncertainty",
                                    f"±{prediction['uncertainty']:.4f}",
                                    delta=None
                                )
                            
                            with col3:
                                confidence = 1.0 / (1.0 + prediction['uncertainty'])
                                st.metric(
                                    "Confidence",
                                    f"{confidence:.1%}",
                                    delta=None
                                )
                            
                            with col4:
                                st.metric(
                                    "Models Used",
                                    len(prediction['individual_predictions']),
                                    delta=None
                                )
                            
                            # Model comparison chart
                            st.plotly_chart(
                                create_model_comparison_chart(
                                    prediction['individual_predictions'],
                                    prediction['weights']
                                ),
                                use_container_width=True
                            )
                            
                            # Individual predictions table
                            st.subheader("Individual Model Predictions")
                            pred_df = pd.DataFrame([
                                {
                                    'Model': model,
                                    'Prediction': f"{pred:.4f}",
                                    'Uncertainty': f"±{prediction['individual_uncertainties'][model]:.4f}",
                                    'Weight': f"{prediction['weights'][model]:.3f}"
                                }
                                for model, pred in prediction['individual_predictions'].items()
                            ])
                            st.dataframe(pred_df, use_container_width=True)
                        
                        else:
                            st.error(f"❌ Prediction failed: {prediction['error']}")
                    
                    except Exception as e:
                        st.error(f"❌ Error: {e}")
    
    with tab2:
        st.header("Model Performance")
        
        if st.session_state.training_complete:
            symbol_for_perf = st.selectbox("Select Symbol", symbols, key="perf_symbol")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("📊 Model Rankings")
                rankings = st.session_state.orchestrator.get_model_rankings(symbol_for_perf)
                
                if rankings:
                    ranking_df = pd.DataFrame([
                        {'Rank': i+1, 'Model': name, 'MAE': f"{error:.6f}"}
                        for i, (name, error) in enumerate(rankings)
                    ])
                    st.dataframe(ranking_df, use_container_width=True)
                    
                    st.success(f"🏆 Best Model: **{rankings[0][0]}**")
                else:
                    st.info("No performance data available yet")
            
            with col2:
                st.subheader("📈 Training Results")
                status = st.session_state.orchestrator.get_system_status(symbol_for_perf)
                
                for model_name, info in status['models'].items():
                    trained_icon = "✅" if info['trained'] else "❌"
                    st.text(f"{trained_icon} {model_name}")
                    
                    if 'recent_mae' in info:
                        st.text(f"   MAE: {info['recent_mae']:.6f}")
        else:
            st.info("Train models first to see performance metrics")
    
    with tab3:
        st.header("Portfolio Management")
        
        st.markdown("""
        ### 💼 RL-Based Portfolio Manager
        
        The system uses **Proximal Policy Optimization (PPO)** to learn optimal trading strategies.
        """)
        
        if st.session_state.training_complete:
            col1, col2 = st.columns(2)
            
            with col1:
                portfolio_value = st.number_input(
                    "Current Portfolio Value ($)",
                    value=10000.0,
                    min_value=0.0,
                    step=1000.0
                )
                
                current_position = st.slider(
                    "Current Position",
                    -1.0, 1.0, 0.0,
                    help="-1 = Full Short, 0 = Neutral, 1 = Full Long"
                )
            
            with col2:
                symbol_for_portfolio = st.selectbox("Select Symbol", symbols, key="portfolio_symbol")
            
            if st.button("🎯 Get Trading Recommendation"):
                with st.spinner("Analyzing..."):
                    try:
                        # Initialize portfolio manager if needed
                        if st.session_state.portfolio_manager is None:
                            st.session_state.portfolio_manager = PortfolioManager()
                        
                        manager = st.session_state.portfolio_manager
                        
                        # Get prediction
                        prediction = st.session_state.orchestrator.predict_ensemble(
                            symbol_for_portfolio,
                            method='weighted_average'
                        )
                        
                        if 'error' not in prediction:
                            # Get action
                            action, target_position = manager.get_action(
                                portfolio_value=portfolio_value,
                                position=current_position,
                                prediction=prediction['prediction'],
                                uncertainty=prediction['uncertainty'],
                                volatility=0.02,  # Default
                                regime=0  # Default
                            )
                            
                            action_names = ['Strong Sell', 'Sell', 'Hold', 'Buy', 'Strong Buy']
                            action_colors = ['#e74c3c', '#ff6b6b', '#95a5a6', '#52c41a', '#2ecc71']
                            
                            # Display recommendation
                            st.markdown(f"""
                            <div style='background-color: {action_colors[action]}; padding: 2rem; border-radius: 1rem; text-align: center;'>
                                <h2 style='color: white; margin: 0;'>Recommendation: {action_names[action]}</h2>
                                <h3 style='color: white; margin-top: 1rem;'>Target Position: {target_position:.2f}</h3>
                            </div>
                            """, unsafe_allow_html=True)
                            
                            st.markdown(f"""
                            ### 📊 Action Details
                            
                            - **Current Position**: {current_position:.2f}
                            - **Target Position**: {target_position:.2f}
                            - **Position Change**: {target_position - current_position:+.2f}
                            - **Prediction**: {prediction['prediction']:.4f}
                            - **Confidence**: {1.0/(1.0+prediction['uncertainty']):.1%}
                            """)
                        else:
                            st.error("❌ Could not get prediction for portfolio decision")
                    
                    except Exception as e:
                        st.error(f"❌ Error: {e}")
        else:
            st.info("Train models first to get portfolio recommendations")
    
    with tab4:
        st.header("System Status")
        
        if st.session_state.training_complete:
            symbol_for_status = st.selectbox("Select Symbol", symbols, key="status_symbol")
            
            status = st.session_state.orchestrator.get_system_status(symbol_for_status)
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("🤖 Model Status")
                trained_count = sum(1 for m in status['models'].values() if m['trained'])
                st.metric("Models Trained", f"{trained_count}/{len(status['models'])}")
                
                for model_name, info in status['models'].items():
                    with st.expander(f"{'✅' if info['trained'] else '❌'} {model_name}"):
                        st.json(info)
            
            with col2:
                st.subheader("📊 Data Quality")
                if 'data_quality' in status:
                    dq = status['data_quality']
                    st.metric("Total Rows", dq.get('total_rows', 'N/A'))
                    st.metric(
                        "Missing Values",
                        f"{dq.get('missing_values', {}).get('percentage', 0):.2f}%"
                    )
                
                st.subheader("🔍 Drift Detection")
                if 'drift_detection' in status and 'drift_statistics' in status['drift_detection']:
                    ds = status['drift_detection']['drift_statistics']
                    st.metric("Total Drifts Detected", ds.get('total_drifts', 0))
                    st.text(f"Trend: {ds.get('error_trend', 'N/A')}")
                else:
                    st.info("No drift data available yet")
        else:
            st.info("Initialize and train models to see system status")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666; padding: 1rem;'>
    <p>🚀 Adaptive FinTech Forecasting System v1.0 | Built with Streamlit & PyTorch</p>
</div>
""", unsafe_allow_html=True)

