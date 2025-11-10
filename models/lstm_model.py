"""
LSTM Model for short-term forecasting (1-5 days)
"""
import torch
import torch.nn as nn
import numpy as np
from typing import Dict, Tuple
import logging
from models.base_model import BaseForecaster

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class LSTMNetwork(nn.Module):
    """LSTM neural network"""
    
    def __init__(self, input_size: int, hidden_size: int = 128, num_layers: int = 2, dropout: float = 0.2):
        super(LSTMNetwork, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True
        )
        
        self.fc = nn.Linear(hidden_size, 1)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        # LSTM forward pass
        lstm_out, _ = self.lstm(x)
        
        # Take output from last time step
        out = lstm_out[:, -1, :]
        out = self.dropout(out)
        out = self.fc(out)
        
        return out


class LSTMForecaster(BaseForecaster):
    """LSTM-based forecaster for short-term predictions"""
    
    def __init__(self, 
                 horizon: int = 5,
                 sequence_length: int = 20,
                 hidden_size: int = 128,
                 num_layers: int = 2,
                 dropout: float = 0.2,
                 learning_rate: float = 0.001):
        """
        Initialize LSTM forecaster
        
        Args:
            horizon: Prediction horizon
            sequence_length: Length of input sequences
            hidden_size: LSTM hidden size
            num_layers: Number of LSTM layers
            dropout: Dropout rate
            learning_rate: Learning rate
        """
        super().__init__(model_name="LSTM", horizon=horizon)
        
        self.sequence_length = sequence_length
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = dropout
        self.learning_rate = learning_rate
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.scaler_X = None
        self.scaler_y = None
        
    def _create_sequences(self, X: np.ndarray, y: np.ndarray = None) -> Tuple:
        """Create sequences for LSTM training"""
        X_seq = []
        y_seq = []
        
        for i in range(len(X) - self.sequence_length):
            X_seq.append(X[i:i + self.sequence_length])
            if y is not None:
                y_seq.append(y[i + self.sequence_length])
        
        X_seq = np.array(X_seq)
        
        if y is not None:
            y_seq = np.array(y_seq)
            return X_seq, y_seq
        
        return X_seq
    
    def train(self, X: np.ndarray, y: np.ndarray, epochs: int = 100, batch_size: int = 32, **kwargs) -> Dict:
        """Train LSTM model"""
        
        # Normalize data
        from sklearn.preprocessing import StandardScaler
        
        if self.scaler_X is None:
            self.scaler_X = StandardScaler()
            X_scaled = self.scaler_X.fit_transform(X)
        else:
            X_scaled = self.scaler_X.transform(X)
        
        if self.scaler_y is None:
            self.scaler_y = StandardScaler()
            y_scaled = self.scaler_y.fit_transform(y.reshape(-1, 1)).flatten()
        else:
            y_scaled = self.scaler_y.transform(y.reshape(-1, 1)).flatten()
        
        # Create sequences
        X_seq, y_seq = self._create_sequences(X_scaled, y_scaled)
        
        if len(X_seq) == 0:
            logger.error("Not enough data to create sequences")
            return {'loss': float('inf')}
        
        # Initialize model
        if self.model is None:
            input_size = X_seq.shape[2]
            self.model = LSTMNetwork(
                input_size=input_size,
                hidden_size=self.hidden_size,
                num_layers=self.num_layers,
                dropout=self.dropout
            ).to(self.device)
        
        # Training setup
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)
        
        # Convert to tensors
        X_tensor = torch.FloatTensor(X_seq).to(self.device)
        y_tensor = torch.FloatTensor(y_seq).to(self.device)
        
        # Training loop
        self.model.train()
        losses = []
        
        for epoch in range(epochs):
            epoch_losses = []
            
            # Mini-batch training
            for i in range(0, len(X_tensor), batch_size):
                batch_X = X_tensor[i:i + batch_size]
                batch_y = y_tensor[i:i + batch_size]
                
                # Forward pass
                outputs = self.model(batch_X).squeeze()
                loss = criterion(outputs, batch_y)
                
                # Backward pass
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                epoch_losses.append(loss.item())
            
            avg_loss = np.mean(epoch_losses)
            losses.append(avg_loss)
            
            if epoch % 10 == 0:
                logger.info(f"Epoch {epoch}/{epochs}, Loss: {avg_loss:.6f}")
        
        self.is_trained = True
        
        return {
            'final_loss': losses[-1],
            'losses': losses
        }
    
    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Make predictions"""
        
        if not self.is_trained:
            logger.warning("Model not trained yet")
            return np.zeros(len(X)), np.zeros(len(X))
        
        # Normalize
        X_scaled = self.scaler_X.transform(X)
        
        # Create sequences
        X_seq = self._create_sequences(X_scaled)
        
        if len(X_seq) == 0:
            return np.zeros(len(X)), np.zeros(len(X))
        
        # Convert to tensor
        X_tensor = torch.FloatTensor(X_seq).to(self.device)
        
        # Predict
        self.model.eval()
        with torch.no_grad():
            predictions = self.model(X_tensor).squeeze().cpu().numpy()
        
        # Denormalize
        predictions = self.scaler_y.inverse_transform(predictions.reshape(-1, 1)).flatten()
        
        # Pad predictions to match input length
        padded_predictions = np.zeros(len(X))
        padded_predictions[self.sequence_length:self.sequence_length + len(predictions)] = predictions
        
        # Estimate uncertainty using dropout at inference (MC Dropout)
        uncertainties = self._estimate_uncertainty(X_tensor)
        padded_uncertainties = np.zeros(len(X))
        padded_uncertainties[self.sequence_length:self.sequence_length + len(uncertainties)] = uncertainties
        
        return padded_predictions, padded_uncertainties
    
    def _estimate_uncertainty(self, X_tensor: torch.Tensor, n_samples: int = 10) -> np.ndarray:
        """Estimate prediction uncertainty using MC Dropout"""
        self.model.train()  # Enable dropout
        
        predictions = []
        with torch.no_grad():
            for _ in range(n_samples):
                pred = self.model(X_tensor).squeeze().cpu().numpy()
                predictions.append(pred)
        
        predictions = np.array(predictions)
        uncertainties = np.std(predictions, axis=0)
        
        self.model.eval()
        return uncertainties

