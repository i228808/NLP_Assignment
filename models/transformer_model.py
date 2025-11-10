"""
Transformer Model for short-term forecasting
"""
import torch
import torch.nn as nn
import numpy as np
from typing import Dict, Tuple
import logging
from models.base_model import BaseForecaster

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TransformerNetwork(nn.Module):
    """Transformer neural network for time series"""
    
    def __init__(self, 
                 input_size: int, 
                 d_model: int = 128,
                 nhead: int = 8,
                 num_layers: int = 3,
                 dropout: float = 0.1):
        super(TransformerNetwork, self).__init__()
        
        self.input_projection = nn.Linear(input_size, d_model)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True
        )
        
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        self.fc = nn.Linear(d_model, 1)
        
    def forward(self, x):
        # Project input to d_model dimensions
        x = self.input_projection(x)
        
        # Transformer encoding
        transformer_out = self.transformer_encoder(x)
        
        # Take output from last time step
        out = transformer_out[:, -1, :]
        out = self.fc(out)
        
        return out


class TransformerForecaster(BaseForecaster):
    """Transformer-based forecaster for short-term predictions"""
    
    def __init__(self,
                 horizon: int = 5,
                 sequence_length: int = 20,
                 d_model: int = 128,
                 nhead: int = 8,
                 num_layers: int = 3,
                 dropout: float = 0.1,
                 learning_rate: float = 0.0005):
        super().__init__(model_name="Transformer", horizon=horizon)
        
        self.sequence_length = sequence_length
        self.d_model = d_model
        self.nhead = nhead
        self.num_layers = num_layers
        self.dropout = dropout
        self.learning_rate = learning_rate
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.scaler_X = None
        self.scaler_y = None
    
    def _create_sequences(self, X: np.ndarray, y: np.ndarray = None) -> Tuple:
        """Create sequences for Transformer training"""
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
        """Train Transformer model"""
        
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
        
        X_seq, y_seq = self._create_sequences(X_scaled, y_scaled)
        
        if len(X_seq) == 0:
            logger.error("Not enough data to create sequences")
            return {'loss': float('inf')}
        
        if self.model is None:
            input_size = X_seq.shape[2]
            self.model = TransformerNetwork(
                input_size=input_size,
                d_model=self.d_model,
                nhead=self.nhead,
                num_layers=self.num_layers,
                dropout=self.dropout
            ).to(self.device)
        
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)
        
        X_tensor = torch.FloatTensor(X_seq).to(self.device)
        y_tensor = torch.FloatTensor(y_seq).to(self.device)
        
        self.model.train()
        losses = []
        
        for epoch in range(epochs):
            epoch_losses = []
            
            for i in range(0, len(X_tensor), batch_size):
                batch_X = X_tensor[i:i + batch_size]
                batch_y = y_tensor[i:i + batch_size]
                
                outputs = self.model(batch_X).squeeze()
                loss = criterion(outputs, batch_y)
                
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
        
        X_scaled = self.scaler_X.transform(X)
        X_seq = self._create_sequences(X_scaled)
        
        if len(X_seq) == 0:
            return np.zeros(len(X)), np.zeros(len(X))
        
        X_tensor = torch.FloatTensor(X_seq).to(self.device)
        
        self.model.eval()
        with torch.no_grad():
            predictions = self.model(X_tensor).squeeze().cpu().numpy()
        
        predictions = self.scaler_y.inverse_transform(predictions.reshape(-1, 1)).flatten()
        
        padded_predictions = np.zeros(len(X))
        padded_predictions[self.sequence_length:self.sequence_length + len(predictions)] = predictions
        
        # Simple uncertainty estimate
        uncertainties = np.abs(predictions * 0.05)  # 5% of prediction
        padded_uncertainties = np.zeros(len(X))
        padded_uncertainties[self.sequence_length:self.sequence_length + len(uncertainties)] = uncertainties
        
        return padded_predictions, padded_uncertainties

