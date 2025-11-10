# 🚀 Adaptive FinTech Forecasting System

## Novel Architecture: Temporal Ensemble with Meta-Learning Orchestrator

An experimental financial forecasting system that combines:
- **Meta-Learning Model Router** - Adaptive model selection based on market conditions
- **Temporal Pyramid Forecasting** - Multi-timescale ensemble with self-correction
- **Elastic Drift Detection** - Dynamic retraining triggered by regime changes
- **RL-Based Portfolio Management** - Continuous learning trading agent

## 🏗️ Architecture Overview

```
Data Sources (Yahoo Finance + Google News)
    ↓
Feature Engineering & Regime Detection
    ↓
Drift Detection ← → Meta-Learning Orchestrator ← → Model Registry
    ↓
Temporal Pyramid Ensemble (LSTM, Transformer, GRU, TCN, Prophet, ARIMA)
    ↓
Prediction Aggregator
    ↓
RL Portfolio Manager
    ↓
Visualization Dashboard
```

## 🎯 Key Innovations

1. **Meta-Learning Orchestrator**: Neural network predicts which model performs best given current market conditions
2. **Temporal Pyramid**: Models operating at different timescales (short/mid/long-term) with adaptive weighting
3. **Elastic Drift Detection**: Multiple drift detectors vote on retraining triggers
4. **Self-Aware Ensemble**: Models communicate uncertainties and dynamically adjust weights

## 🚀 Quick Start

### Installation

```bash
# Install dependencies
pip install -r requirements.txt

# Set up configuration
cp .env.example .env
# Edit .env with your settings
```

### Running the System

```bash
# Run the complete forecasting pipeline
python main.py --symbols AAPL,GOOGL,TSLA --mode train

# Run prediction and trading
python main.py --symbols AAPL --mode predict

# Launch interactive dashboard
streamlit run dashboard.py
```

### Using Docker

```bash
# Build and run all services
docker-compose up -d

# View logs
docker-compose logs -f

# Stop services
docker-compose down
```

## 📊 Components

### 1. Data Ingestion (`services/data_ingestion.py`)
- Yahoo Finance integration for OHLCV data
- Google News sentiment extraction
- Real-time streaming support

### 2. Feature Engineering (`services/feature_engineering.py`)
- Technical indicators (RSI, MACD, Bollinger Bands, etc.)
- Market regime classification
- Sentiment scores

### 3. Drift Detection (`services/drift_detection.py`)
- ADWIN, Page-Hinkley, DDM algorithms
- Multi-detector voting system
- Adaptive retraining triggers

### 4. Temporal Pyramid Ensemble (`models/`)
- Short-term: LSTM, Transformer
- Mid-term: GRU, TCN
- Long-term: Prophet, ARIMA-GARCH

### 5. Meta-Learning Orchestrator (`services/meta_learning.py`)
- Model performance predictor
- Dynamic weight adjustment
- Confidence-based selection

### 6. RL Portfolio Manager (`services/portfolio_manager.py`)
- PPO agent with continuous learning
- Risk-adjusted position sizing
- Kelly Criterion optimization

### 7. Visualization Dashboard (`dashboard.py`)
- Interactive candlestick charts
- Real-time metrics
- Error overlays and confidence bands

## 📈 Usage Examples

### Train Models

```python
from main import AdaptiveForecaster

forecaster = AdaptiveForecaster(symbols=['AAPL', 'GOOGL'])
forecaster.train(days=365)
```

### Generate Predictions

```python
predictions = forecaster.predict(horizon=5)
print(f"5-day forecast: {predictions}")
```

### Run Trading Strategy

```python
from services.portfolio_manager import RLPortfolioManager

manager = RLPortfolioManager(initial_capital=10000)
manager.train(episodes=1000)
results = manager.backtest()
```

## 🧪 Experimental Features

- **Adaptive Learning Strategies**: Incremental fine-tuning with experience replay
- **Regime-Aware Switching**: HMM-based market regime classification
- **Online Weight Adaptation**: Exponential weighted moving averages for ensemble
- **Continuous Evaluation**: Real-time metric tracking and alerts

## 📊 Evaluation Metrics

- MAE, RMSE, MAPE
- Directional Accuracy
- Sharpe Ratio
- Maximum Drawdown
- Win Rate
- Risk-Adjusted Returns

## 🛠️ Technology Stack

**Backend**: Python, FastAPI, Celery  
**ML/DL**: PyTorch, scikit-learn, statsmodels, Prophet  
**Online Learning**: River  
**RL**: Stable-Baselines3  
**Visualization**: Plotly, Streamlit  
**Storage**: PostgreSQL, Redis, MLflow  

## 📝 Configuration

Edit `.env` file:

```env
# Data Sources
YAHOO_FINANCE_SYMBOLS=AAPL,GOOGL,TSLA,MSFT
PREDICTION_HORIZON=5
LOOKBACK_DAYS=365

# Model Settings
BATCH_SIZE=32
LEARNING_RATE=0.001
EPOCHS=100

# Trading Settings
INITIAL_CAPITAL=10000
RISK_PER_TRADE=0.02
MAX_POSITION_SIZE=0.3

# Drift Detection
DRIFT_THRESHOLD=0.05
MIN_DETECTORS_AGREE=2
```

## 🧪 Testing

```bash
# Run all tests
pytest tests/

# Run specific test suite
pytest tests/test_models.py -v

# Run with coverage
pytest --cov=. tests/
```

## 📚 Project Structure

```
.
├── main.py                          # Main orchestration script
├── dashboard.py                     # Streamlit dashboard
├── config.py                        # Configuration management
├── requirements.txt                 # Python dependencies
├── docker-compose.yml              # Container orchestration
├── services/
│   ├── data_ingestion.py           # Yahoo Finance + Google News
│   ├── feature_engineering.py      # Technical indicators & features
│   ├── drift_detection.py          # Concept drift detection
│   ├── meta_learning.py            # Meta-model orchestrator
│   ├── portfolio_manager.py        # RL trading agent
│   └── evaluation.py               # Continuous evaluation
├── models/
│   ├── lstm_model.py               # LSTM forecaster
│   ├── transformer_model.py        # Transformer forecaster
│   ├── gru_model.py                # GRU forecaster
│   ├── tcn_model.py                # Temporal CNN
│   ├── prophet_model.py            # Prophet wrapper
│   └── arima_garch_model.py        # Statistical models
├── utils/
│   ├── data_utils.py               # Data processing utilities
│   ├── model_utils.py              # Model management
│   └── visualization.py            # Plotting functions
└── tests/
    ├── test_data_ingestion.py
    ├── test_models.py
    └── test_portfolio.py
```

## 🤝 Contributing

This is an experimental research project. Contributions, ideas, and feedback are welcome!

## ⚠️ Disclaimer

This system is for educational and research purposes only. Not financial advice. Past performance does not guarantee future results. Always do your own research before making investment decisions.

## 📄 License

MIT License

## 🙏 Acknowledgments

Built as part of NLP Assignment 3, demonstrating novel applications of adaptive learning and meta-learning in financial forecasting.

