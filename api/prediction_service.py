"""
Prediction API Service
FastAPI REST API for real-time predictions and system management
"""
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Dict, Optional
from datetime import datetime
import logging
import uvicorn

from services.model_orchestrator import ModelOrchestrator
from services.portfolio_manager import PortfolioManager
import numpy as np
from config import settings # Import settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Adaptive FinTech Forecasting API",
    description="Real-time stock/crypto forecasting with adaptive ensemble models",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global state
orchestrator: Optional[ModelOrchestrator] = None
# portfolio_managers: Dict[str, PortfolioManager] = {} # Removed, now managed by orchestrator


# Pydantic models for request/response
class InitializeRequest(BaseModel):
    symbols: List[str] = Field(..., description="List of stock/crypto symbols")
    horizon: int = Field(5, description="Forecast horizon in days", ge=1, le=30)
    enable_drift_detection: bool = Field(True, description="Enable drift detection")
    enable_meta_learning: bool = Field(True, description="Enable meta-learning")


class TrainRequest(BaseModel):
    symbol: str = Field(..., description="Stock symbol to train")
    epochs: int = Field(50, description="Training epochs", ge=1, le=200)
    batch_size: int = Field(32, description="Batch size", ge=8, le=128)


class PredictRequest(BaseModel):
    symbol: str = Field(..., description="Stock symbol to predict")
    method: str = Field("weighted_average", description="Ensemble method")


class PortfolioActionRequest(BaseModel):
    symbol: str = Field(..., description="Stock symbol")
    # Removed portfolio_value and current_position as they are managed by the orchestrator's PortfolioManager
    current_price: float = Field(..., description="Current price of the asset", gt=0)


class UpdateActualRequest(BaseModel):
    symbol: str = Field(..., description="Stock symbol")
    actual_value: float = Field(..., description="Actual observed value")


class PortfolioSummaryResponse(BaseModel):
    initial_capital: float
    current_value: float
    current_position: float
    total_trades: int
    transaction_cost_pct: float


class PortfolioPerformanceResponse(BaseModel):
    total_return: float
    annualized_return: float
    volatility: float
    sharpe_ratio: float
    num_data_points: int


class PortfolioHistoryEntry(BaseModel):
    timestamp: Optional[datetime]
    portfolio_value: float


class PortfolioHistoryResponse(BaseModel):
    symbol: str
    history: List[PortfolioHistoryEntry]


class MultiAssetTradeResult(BaseModel):
    symbol: str
    date: str
    current_price: float
    predicted_return: float
    action_id: int
    action_str: str
    target_position: float
    portfolio_value_after_trade: float


class OverallPortfolioPerformanceResponse(BaseModel):
    overall_total_return: float = 0.0
    overall_annualized_return: float = 0.0
    overall_volatility: float = 0.0
    overall_sharpe_ratio: float = 0.0
    num_active_portfolios: int = 0


class MultiAssetTradeResponse(BaseModel):
    status: str
    message: str
    overall_portfolio_value: float
    all_trade_results: List[MultiAssetTradeResult]
    overall_performance_metrics: OverallPortfolioPerformanceResponse
    timestamp: str


class PortfolioActionResponse(BaseModel):
    status: str
    symbol: str
    action: str
    action_id: int
    target_position: float
    current_position: float
    position_change: float
    prediction: float
    uncertainty: float = Field(..., description="Uncertainty of the prediction")
    confidence: float
    portfolio_summary: PortfolioSummaryResponse # Include portfolio summary
    portfolio_performance: PortfolioPerformanceResponse # Include performance metrics
    timestamp: str


# API Endpoints
@app.get("/")
async def root():
    """API root endpoint"""
    return {
        "message": "Adaptive FinTech Forecasting API",
        "version": "1.0.0",
        "status": "online",
        "timestamp": datetime.now().isoformat()
    }


@app.post("/initialize")
async def initialize(request: InitializeRequest):
    """Initialize the forecasting system"""
    global orchestrator
    
    try:
        logger.info(f"Initializing system with symbols: {request.symbols}")
        
        orchestrator = ModelOrchestrator(
            symbols=request.symbols,
            settings_obj=settings, # Correctly placed
            horizon=request.horizon,
            enable_drift_detection=request.enable_drift_detection,
            enable_meta_learning=request.enable_meta_learning,
            model_save_dir="saved_models" # Explicitly pass the default value
        )
        
        return {
            "status": "success",
            "message": f"System initialized for {len(request.symbols)} symbols",
            "symbols": request.symbols,
            "models": orchestrator.model_names,
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Initialization failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/train")
async def train_models(request: TrainRequest, background_tasks: BackgroundTasks):
    """Train all models for a symbol"""
    global orchestrator
    
    if orchestrator is None:
        raise HTTPException(status_code=400, detail="System not initialized. Call /initialize first.")
    
    if request.symbol not in orchestrator.symbols:
        raise HTTPException(status_code=404, detail=f"Symbol {request.symbol} not found")
    
    try:
        logger.info(f"Training models for {request.symbol}")
        
        # Train in background if requested
        results = orchestrator.train_all_models(
            request.symbol,
            epochs=request.epochs,
            batch_size=request.batch_size
        )
        
        successful = sum(1 for r in results.values() if r.get('status') == 'success')
        
        return {
            "status": "success",
            "message": f"Training complete for {request.symbol}",
            "symbol": request.symbol,
            "models_trained": successful,
            "total_models": len(results),
            "results": results,
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Training failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict")
async def predict(request: PredictRequest):
    """Get ensemble prediction for a symbol"""
    global orchestrator
    
    if orchestrator is None:
        raise HTTPException(status_code=400, detail="System not initialized")
    
    if request.symbol not in orchestrator.symbols:
        raise HTTPException(status_code=404, detail=f"Symbol {request.symbol} not found")
    
    try:
        prediction = orchestrator.predict_ensemble(request.symbol, method=request.method)
        
        if 'error' in prediction:
            raise HTTPException(status_code=500, detail=prediction['error'])
        
        return {
            "status": "success",
            "symbol": prediction['symbol'],
            "prediction": float(prediction['prediction']),
            "uncertainty": float(prediction['uncertainty']),
            "confidence": 1.0 / (1.0 + float(prediction['uncertainty'])),
            "individual_predictions": {
                k: float(v) for k, v in prediction['individual_predictions'].items()
            },
            "weights": {
                k: float(v) for k, v in prediction['weights'].items()
            },
            "method": prediction['method'],
            "timestamp": prediction['timestamp']
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/status/{symbol}")
async def get_status(symbol: str):
    """Get system status for a symbol"""
    global orchestrator
    
    if orchestrator is None:
        raise HTTPException(status_code=400, detail="System not initialized")
    
    if symbol not in orchestrator.symbols:
        raise HTTPException(status_code=404, detail=f"Symbol {symbol} not found")
    
    try:
        status = orchestrator.get_system_status(symbol)
        
        return {
            "status": "success",
            "data": status
        }
        
    except Exception as e:
        logger.error(f"Status retrieval failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/rankings/{symbol}")
async def get_rankings(symbol: str):
    """Get model performance rankings"""
    global orchestrator
    
    if orchestrator is None:
        raise HTTPException(status_code=400, detail="System not initialized")
    
    if symbol not in orchestrator.symbols:
        raise HTTPException(status_code=404, detail=f"Symbol {symbol} not found")
    
    try:
        rankings = orchestrator.get_model_rankings(symbol)
        
        return {
            "status": "success",
            "symbol": symbol,
            "rankings": [
                {"model": name, "mae": float(error), "rank": i+1}
                for i, (name, error) in enumerate(rankings)
            ],
            "best_model": rankings[0][0] if rankings else None,
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Rankings retrieval failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/portfolio/action", response_model=PortfolioActionResponse)
async def get_portfolio_action(request: PortfolioActionRequest):
    """Get recommended portfolio action using RL and update portfolio state"""
    global orchestrator
    
    if orchestrator is None:
        raise HTTPException(status_code=400, detail="System not initialized")
    
    if request.symbol not in orchestrator.symbols:
        raise HTTPException(status_code=404, detail=f"Symbol {request.symbol} not found in initialized symbols.")

    try:
        # Make trading decision via orchestrator
        action_id, target_position, portfolio_summary = \
            orchestrator.make_trading_decision(request.symbol, request.current_price)
        
        # Get portfolio performance and ensemble prediction for response
        portfolio_performance = orchestrator.get_portfolio_performance(request.symbol)
        ensemble_result = orchestrator.predict_ensemble(request.symbol, method='meta_learning')
        prediction = ensemble_result.get('prediction', 0.0)
        uncertainty = ensemble_result.get('uncertainty', 0.0)

        action_names = ['Strong Sell', 'Sell', 'Hold', 'Buy', 'Strong Buy']
        
        return {
            "status": "success",
            "symbol": request.symbol,
            "action": action_names[action_id],
            "action_id": int(action_id),
            "target_position": float(target_position),
            "current_position": float(portfolio_summary.get('current_position', 0.0)), # From updated summary
            "position_change": float(target_position - portfolio_summary.get('current_position', 0.0)),
            "prediction": float(prediction),
            "uncertainty": float(uncertainty),
            "confidence": 1.0 / (1.0 + float(uncertainty)),
            "portfolio_summary": PortfolioSummaryResponse(**portfolio_summary),
            "portfolio_performance": PortfolioPerformanceResponse(**portfolio_performance),
            "timestamp": datetime.now().isoformat()
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Portfolio action failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/portfolio/trade_multiple", response_model=MultiAssetTradeResponse)
async def trade_multiple_assets():
    """
    Triggers multi-asset trading decisions across all initialized symbols.
    """
    global orchestrator

    if orchestrator is None:
        raise HTTPException(status_code=400, detail="System not initialized. Call /initialize first.")
    
    try:
        logger.info("Initiating multi-asset trading...")
        trade_results = orchestrator.execute_multi_asset_trades(orchestrator.symbols)
        
        return {
            "status": "success",
            "message": f"Multi-asset trading executed for {len(orchestrator.symbols)} symbols.",
            "overall_portfolio_value": trade_results.get('overall_portfolio_value', 0.0),
            "all_trade_results": trade_results.get('all_trade_results', []),
            "overall_performance_metrics": OverallPortfolioPerformanceResponse(**trade_results.get('overall_performance_metrics', {})),
            "timestamp": datetime.now().isoformat()
        }

    except Exception as e:
        logger.error(f"Multi-asset trading failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/portfolio/metrics/{symbol}", response_model=PortfolioPerformanceResponse)
async def get_portfolio_metrics(symbol: str):
    """Get current portfolio performance metrics for a symbol"""
    global orchestrator

    if orchestrator is None:
        raise HTTPException(status_code=400, detail="System not initialized")

    if symbol not in orchestrator.symbols:
        raise HTTPException(status_code=404, detail=f"Symbol {symbol} not found in initialized symbols.")
    
    try:
        metrics = orchestrator.get_portfolio_performance(symbol)
        return PortfolioPerformanceResponse(**metrics)
    except Exception as e:
        logger.error(f"Failed to retrieve portfolio metrics for {symbol}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/portfolio/history/{symbol}", response_model=PortfolioHistoryResponse)
async def get_portfolio_history(symbol: str):
    """Get portfolio value history for a symbol"""
    global orchestrator

    if orchestrator is None:
        raise HTTPException(status_code=400, detail="System not initialized")

    if symbol not in orchestrator.symbols:
        raise HTTPException(status_code=404, detail=f"Symbol {symbol} not found in initialized symbols.")
    
    try:
        history_data = orchestrator.get_portfolio_history(symbol)
        return PortfolioHistoryResponse(symbol=symbol, history=history_data)
    except Exception as e:
        logger.error(f"Failed to retrieve portfolio history for {symbol}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/update")
async def update_with_actual(request: UpdateActualRequest):
    """Update system with actual observed value"""
    global orchestrator
    
    if orchestrator is None:
        raise HTTPException(status_code=400, detail="System not initialized")
    
    if request.symbol not in orchestrator.symbols:
        raise HTTPException(status_code=404, detail=f"Symbol {request.symbol} not found")
    
    try:
        orchestrator.update_with_actual(request.symbol, request.actual_value)
        
        return {
            "status": "success",
            "message": "System updated with actual value",
            "symbol": request.symbol,
            "actual_value": request.actual_value,
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Update failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    global orchestrator
    
    is_initialized = orchestrator is not None
    
    health_status = {
        "status": "healthy" if is_initialized else "uninitialized",
        "initialized": is_initialized,
        "timestamp": datetime.now().isoformat()
    }
    
    if is_initialized:
        health_status["symbols"] = orchestrator.symbols
        health_status["models"] = orchestrator.model_names
    
    return health_status


if __name__ == "__main__":
    print("="*70)
    print("  Adaptive FinTech Forecasting API")
    print("="*70)
    print("\n🚀 Starting API server...")
    print("📡 API will be available at: http://localhost:8000")
    print("📚 API docs available at: http://localhost:8000/docs")
    print("\n")
    
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info"
    )

