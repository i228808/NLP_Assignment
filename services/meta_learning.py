"""
Meta-Learning Orchestrator Service
Uses a meta-model to predict which forecasting model will perform best
"""
import numpy as np
import torch
import torch.nn as nn
from typing import Dict, List, Tuple, Optional
import logging
from collections import deque

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MetaModelNetwork(nn.Module):
    """Neural network for predicting model performance"""
    
    def __init__(self, input_size: int, num_models: int, hidden_size: int = 64):
        super(MetaModelNetwork, self).__init__()
        
        self.network = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_size, num_models),
            nn.Softmax(dim=1)
        )
    
    def forward(self, x):
        return self.network(x)


class MetaLearningOrchestrator:
    """
    Meta-learning orchestrator that predicts which model will perform best
    """
    
    def __init__(self, 
                 model_names: List[str],
                 update_frequency: int = 10):
        """
        Initialize meta-learning orchestrator
        
        Args:
            model_names: List of model names in the ensemble
            update_frequency: How often to update meta-model (in predictions)
        """
        self.model_names = model_names
        self.num_models = len(model_names)
        self.update_frequency = update_frequency
        
        # Meta-model
        self.meta_model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Performance history for each model
        self.model_errors = {name: deque(maxlen=100) for name in model_names}
        self.market_state_history = deque(maxlen=100)
        self.best_model_history = deque(maxlen=100)
        
        # Current weights
        self.current_weights = np.ones(self.num_models) / self.num_models
        
        # Prediction counter
        self.prediction_count = 0
        
    def _extract_market_state(self, 
                              recent_errors: Dict[str, float],
                              volatility: float,
                              volume_trend: float,
                              regime_label: int,
                              sentiment_score: float) -> np.ndarray:
        """
        Extract market state features for meta-model
        
        Args:
            recent_errors: Recent MAE for each model
            volatility: Current volatility
            volume_trend: Volume trend
            regime_label: Market regime (0, 1, 2)
            sentiment_score: Sentiment score
            
        Returns:
            Feature vector
        """
        features = []
        
        # Model performance features
        for model_name in self.model_names:
            features.append(recent_errors.get(model_name, 0.0))
        
        # Market features
        features.extend([
            volatility,
            volume_trend,
            regime_label,
            sentiment_score
        ])
        
        return np.array(features, dtype=np.float32)
    
    def update_performance(self, 
                          model_name: str, 
                          error: float,
                          market_state: Dict):
        """
        Update model performance history
        
        Args:
            model_name: Name of the model
            error: Prediction error
            market_state: Current market state features
        """
        if model_name in self.model_errors:
            self.model_errors[model_name].append(error)
        
        # Store market state
        self.market_state_history.append(market_state)
        
        # Determine best model for this state
        current_errors = {name: (errors[-1] if errors else float('inf')) 
                         for name, errors in self.model_errors.items()}
        best_model = min(current_errors, key=current_errors.get)
        best_model_idx = self.model_names.index(best_model)
        self.best_model_history.append(best_model_idx)
        
        # Update prediction count
        self.prediction_count += 1
        
        # Update meta-model periodically
        if self.prediction_count % self.update_frequency == 0:
            self._update_meta_model()
    
    def _update_meta_model(self):
        """Update meta-model with recent performance data"""
        
        if len(self.market_state_history) < 20:
            logger.info("Not enough data to update meta-model")
            return
        
        # Prepare training data
        X = []
        y = []
        
        for state, best_model_idx in zip(self.market_state_history, self.best_model_history):
            # Extract features from state dict
            features = self._extract_market_state(
                recent_errors={name: state.get(f'error_{name}', 0.0) for name in self.model_names},
                volatility=state.get('volatility', 0.0),
                volume_trend=state.get('volume_trend', 0.0),
                regime_label=state.get('regime', 1),
                sentiment_score=state.get('sentiment', 0.0)
            )
            X.append(features)
            y.append(best_model_idx)
        
        X = np.array(X)
        y = np.array(y)
        
        # Initialize meta-model if needed
        if self.meta_model is None:
            input_size = X.shape[1]
            self.meta_model = MetaModelNetwork(
                input_size=input_size,
                num_models=self.num_models
            ).to(self.device)
        
        # Train meta-model
        self._train_meta_model(X, y)
    
    def _train_meta_model(self, X: np.ndarray, y: np.ndarray, epochs: int = 50):
        """Train the meta-model"""
        
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(self.meta_model.parameters(), lr=0.001)
        
        X_tensor = torch.FloatTensor(X).to(self.device)
        y_tensor = torch.LongTensor(y).to(self.device)
        
        self.meta_model.train()
        
        for epoch in range(epochs):
            optimizer.zero_grad()
            outputs = self.meta_model(X_tensor)
            loss = criterion(outputs, y_tensor)
            loss.backward()
            optimizer.step()
        
        logger.info(f"Meta-model updated. Final loss: {loss.item():.6f}")
    
    def select_models(self, market_state: Dict) -> Dict[str, float]:
        """
        Select models and their weights based on current market state
        
        Args:
            market_state: Current market state features
            
        Returns:
            Dictionary mapping model names to confidence scores
        """
        
        # If meta-model not trained, use equal weights
        if self.meta_model is None:
            return {name: 1.0 / self.num_models for name in self.model_names}
        
        # Extract features
        features = self._extract_market_state(
            recent_errors={name: (list(errors)[-1] if errors else 0.0) 
                          for name, errors in self.model_errors.items()},
            volatility=market_state.get('volatility', 0.0),
            volume_trend=market_state.get('volume_trend', 0.0),
            regime_label=market_state.get('regime', 1),
            sentiment_score=market_state.get('sentiment', 0.0)
        )
        
        # Predict confidence scores
        self.meta_model.eval()
        with torch.no_grad():
            features_tensor = torch.FloatTensor(features).unsqueeze(0).to(self.device)
            confidence_scores = self.meta_model(features_tensor).cpu().numpy()[0]
        
        # Update current weights
        self.current_weights = confidence_scores
        
        # Return as dictionary
        weights = {name: score for name, score in zip(self.model_names, confidence_scores)}
        
        return weights
    
    def get_adaptive_weights(self, market_state: Dict, top_k: int = None) -> Dict[str, float]:
        """
        Get adaptive weights, optionally selecting only top-k models
        
        Args:
            market_state: Current market state
            top_k: Number of top models to select (None = use all)
            
        Returns:
            Dictionary of model weights
        """
        weights = self.select_models(market_state)
        
        if top_k is not None and top_k < len(weights):
            # Select top-k models
            sorted_models = sorted(weights.items(), key=lambda x: x[1], reverse=True)
            top_models = dict(sorted_models[:top_k])
            
            # Renormalize
            total = sum(top_models.values())
            top_models = {name: weight/total for name, weight in top_models.items()}
            
            return top_models
        
        return weights
    
    def get_statistics(self) -> Dict:
        """Get meta-learning statistics"""
        
        avg_errors = {}
        for name, errors in self.model_errors.items():
            if errors:
                avg_errors[name] = np.mean(list(errors))
            else:
                avg_errors[name] = 0.0
        
        return {
            'current_weights': dict(zip(self.model_names, self.current_weights)),
            'average_errors': avg_errors,
            'predictions_count': self.prediction_count,
            'meta_model_trained': self.meta_model is not None
        }


class EnsembleAggregator:
    """
    Aggregate predictions from multiple models using adaptive weights
    """
    
    def __init__(self, aggregation_method: str = 'weighted_average'):
        """
        Initialize ensemble aggregator
        
        Args:
            aggregation_method: Method for aggregation ('weighted_average', 'median', 'best')
        """
        self.aggregation_method = aggregation_method
    
    def aggregate(self, 
                  predictions: Dict[str, np.ndarray],
                  uncertainties: Dict[str, np.ndarray],
                  weights: Dict[str, float]) -> Tuple[np.ndarray, np.ndarray]:
        """
        Aggregate predictions from multiple models
        
        Args:
            predictions: Dictionary of model predictions
            uncertainties: Dictionary of model uncertainties
            weights: Dictionary of model weights
            
        Returns:
            Tuple of (aggregated_predictions, aggregated_uncertainties)
        """
        
        if self.aggregation_method == 'weighted_average':
            return self._weighted_average(predictions, uncertainties, weights)
        elif self.aggregation_method == 'median':
            return self._median_aggregate(predictions, uncertainties)
        elif self.aggregation_method == 'best':
            return self._best_model(predictions, uncertainties, weights)
        else:
            raise ValueError(f"Unknown aggregation method: {self.aggregation_method}")
    
    def _weighted_average(self, 
                          predictions: Dict[str, np.ndarray],
                          uncertainties: Dict[str, np.ndarray],
                          weights: Dict[str, float]) -> Tuple[np.ndarray, np.ndarray]:
        """Weighted average aggregation"""
        
        # Initialize arrays
        result_shape = next(iter(predictions.values())).shape
        agg_pred = np.zeros(result_shape)
        agg_unc = np.zeros(result_shape)
        
        total_weight = sum(weights.values())
        
        # Weighted combination
        for model_name, pred in predictions.items():
            weight = weights.get(model_name, 0.0) / total_weight
            agg_pred += weight * pred
            
            if model_name in uncertainties:
                agg_unc += weight * uncertainties[model_name]
        
        return agg_pred, agg_unc
    
    def _median_aggregate(self,
                          predictions: Dict[str, np.ndarray],
                          uncertainties: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        """Median aggregation"""
        
        pred_array = np.array(list(predictions.values()))
        unc_array = np.array(list(uncertainties.values()))
        
        agg_pred = np.median(pred_array, axis=0)
        agg_unc = np.median(unc_array, axis=0)
        
        return agg_pred, agg_unc
    
    def _best_model(self,
                    predictions: Dict[str, np.ndarray],
                    uncertainties: Dict[str, np.ndarray],
                    weights: Dict[str, float]) -> Tuple[np.ndarray, np.ndarray]:
        """Select best model's prediction"""
        
        best_model = max(weights, key=weights.get)
        
        return predictions[best_model], uncertainties[best_model]

