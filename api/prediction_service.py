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
portfolio_managers: Dict[str, PortfolioManager] = {}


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
    portfolio_value: float = Field(..., description="Current portfolio value", gt=0)
    current_position: float = Field(0.0, description="Current position", ge=-1, le=1)


class UpdateActualRequest(BaseModel):
    symbol: str = Field(..., description="Stock symbol")
    actual_value: float = Field(..., description="Actual observed value")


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
            horizon=request.horizon,
            enable_drift_detection=request.enable_drift_detection,
            enable_meta_learning=request.enable_meta_learning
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


@app.post("/portfolio/action")
async def get_portfolio_action(request: PortfolioActionRequest):
    """Get recommended portfolio action using RL"""
    global orchestrator, portfolio_managers
    
    if orchestrator is None:
        raise HTTPException(status_code=400, detail="System not initialized")
    
    try:
        # Initialize portfolio manager if needed
        if request.symbol not in portfolio_managers:
            portfolio_managers[request.symbol] = PortfolioManager()
        
        manager = portfolio_managers[request.symbol]
        
        # Get current prediction
        prediction = orchestrator.predict_ensemble(request.symbol, method='weighted_average')
        
        if 'error' in prediction:
            raise HTTPException(status_code=500, detail=prediction['error'])
        
        # Get latest data for volatility and regime
        status = orchestrator.get_system_status(request.symbol)
        volatility = 0.02  # Default
        regime = 0  # Default
        
        # Get action from RL agent
        action, target_position = manager.get_action(
            portfolio_value=request.portfolio_value,
            position=request.current_position,
            prediction=float(prediction['prediction']),
            uncertainty=float(prediction['uncertainty']),
            volatility=volatility,
            regime=regime
        )
        
        action_names = ['Strong Sell', 'Sell', 'Hold', 'Buy', 'Strong Buy']
        
        return {
            "status": "success",
            "symbol": request.symbol,
            "action": action_names[action],
            "action_id": int(action),
            "target_position": float(target_position),
            "current_position": float(request.current_position),
            "position_change": float(target_position - request.current_position),
            "prediction": float(prediction['prediction']),
            "confidence": 1.0 / (1.0 + float(prediction['uncertainty'])),
            "timestamp": datetime.now().isoformat()
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Portfolio action failed: {e}")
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

