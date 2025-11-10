"""
Portfolio Management with Reinforcement Learning
Uses PPO (Proximal Policy Optimization) for continuous learning
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
import logging
from datetime import datetime, timedelta
from collections import deque
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
import torch

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TradingEnvironment(gym.Env):
    """
    Custom Trading Environment for RL
    
    State Space:
    - Portfolio value (normalized)
    - Current position (-1 to 1, short to long)
    - Price prediction (normalized)
    - Prediction uncertainty
    - Current volatility
    - Market regime (one-hot)
    
    Action Space:
    - 0: Strong Sell (-1.0)
    - 1: Sell (-0.5)
    - 2: Hold (0.0)
    - 3: Buy (0.5)
    - 4: Strong Buy (1.0)
    """
    
    def __init__(self, 
                 initial_capital: float = 10000.0,
                 transaction_cost: float = 0.001,
                 max_position: float = 1.0):
        super().__init__()
        
        self.initial_capital = initial_capital
        self.transaction_cost = transaction_cost
        self.max_position = max_position
        
        # Action space: 5 discrete actions
        self.action_space = spaces.Discrete(5)
        
        # State space: [portfolio_value, position, prediction, uncertainty, 
        #                volatility, regime_0, regime_1, regime_2]
        self.observation_space = spaces.Box(
            low=-np.inf, 
            high=np.inf, 
            shape=(8,), 
            dtype=np.float32
        )
        
        # Episode data
        self.prices = None
        self.predictions = None
        self.uncertainties = None
        self.volatilities = None
        self.regimes = None
        
        # Add timestamps for portfolio history
        self.data_timestamps = None # Store actual datetime objects
        
        # State variables
        self.reset()
    
    def set_data(self, 
                 prices: np.ndarray,
                 predictions: np.ndarray,
                 uncertainties: np.ndarray,
                 volatilities: np.ndarray,
                 regimes: np.ndarray,
                 timestamps: List[datetime]): # Add timestamps parameter
        """Set episode data"""
        self.prices = prices
        self.predictions = predictions
        self.uncertainties = uncertainties
        self.volatilities = volatilities
        self.regimes = regimes
        self.data_timestamps = timestamps
        self.max_steps = len(prices) - 1
    
    def reset(self, seed=None, options=None):
        """Reset environment to initial state"""
        super().reset(seed=seed)
        
        self.capital = self.initial_capital
        self.position = 0.0  # Current position size (-1 to 1)
        self.current_step = 0
        self.portfolio_value = self.initial_capital
        self.trade_history = []
        self.portfolio_value_history = [self.initial_capital] # Initialize with starting capital
        self.timestamps = [self.data_timestamps[0]] if self.data_timestamps and len(self.data_timestamps) > 0 else []
        
        return self._get_observation(), {}
    
    def _get_observation(self) -> np.ndarray:
        """Get current state observation"""
        if self.prices is None or self.current_step >= len(self.prices):
            return np.zeros(8, dtype=np.float32)
        
        # Normalize portfolio value
        portfolio_norm = self.portfolio_value / self.initial_capital
        
        # Current position
        position = self.position
        
        # Prediction (normalized by current price)
        prediction = self.predictions[self.current_step] if self.predictions is not None else 0.0
        
        # Uncertainty
        uncertainty = self.uncertainties[self.current_step] if self.uncertainties is not None else 0.0
        
        # Volatility
        volatility = self.volatilities[self.current_step] if self.volatilities is not None else 0.0
        
        # Market regime (one-hot encoding)
        regime = self.regimes[self.current_step] if self.regimes is not None else 0
        regime_one_hot = np.zeros(3)
        if 0 <= regime < 3:
            regime_one_hot[int(regime)] = 1.0
        
        obs = np.array([
            portfolio_norm,
            position,
            prediction,
            uncertainty,
            volatility,
            regime_one_hot[0],
            regime_one_hot[1],
            regime_one_hot[2]
        ], dtype=np.float32)
        
        return obs
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """Execute one step in the environment"""
        if self.prices is None:
            return self._get_observation(), 0.0, True, False, {}
        
        # Map action to position change
        action_map = {0: -1.0, 1: -0.5, 2: 0.0, 3: 0.5, 4: 1.0}
        target_position = action_map[action]
        
        # Calculate position change
        position_change = target_position - self.position
        
        # Current and next price
        current_price = self.prices[self.current_step]
        next_step = min(self.current_step + 1, len(self.prices) - 1)
        next_price = self.prices[next_step]
        
        # Calculate transaction cost
        transaction_cost = abs(position_change) * current_price * self.transaction_cost
        
        # Update position
        old_position = self.position
        self.position = target_position
        
        # Calculate return
        price_return = (next_price - current_price) / current_price
        position_return = old_position * price_return
        
        # Update portfolio value
        old_portfolio = self.portfolio_value
        self.portfolio_value = self.portfolio_value * (1 + position_return) - transaction_cost
        
        # Record portfolio value history
        self.portfolio_value_history.append(self.portfolio_value)
        # Record the timestamp for this step
        if self.data_timestamps and self.current_step < len(self.data_timestamps):
            self.timestamps.append(self.data_timestamps[self.current_step])
        
        # Calculate reward (risk-adjusted return)
        reward = self._calculate_reward(position_return, transaction_cost)
        
        # Record trade
        self.trade_history.append({
            'step': self.current_step,
            'action': action,
            'position': self.position,
            'price': current_price,
            'portfolio_value': self.portfolio_value,
            'reward': reward
        })
        
        # Move to next step
        self.current_step += 1
        done = self.current_step >= self.max_steps
        
        return self._get_observation(), reward, done, False, {}
    
    def _calculate_reward(self, position_return: float, transaction_cost: float) -> float:
        """
        Calculate reward with risk adjustment
        
        Reward components:
        1. Return on position
        2. Penalty for transaction costs
        3. Penalty for excessive risk (volatility)
        """
        # Base reward from return
        reward = position_return * 100  # Scale up
        
        # Penalty for transaction cost
        reward -= transaction_cost * 10
        
        # Risk penalty (penalize high volatility positions)
        if self.volatilities is not None and self.current_step < len(self.volatilities):
            volatility = self.volatilities[self.current_step]
            risk_penalty = abs(self.position) * volatility * 0.5
            reward -= risk_penalty
        
        # Bonus for using predictions well
        if self.predictions is not None and self.current_step < len(self.predictions):
            prediction = self.predictions[self.current_step]
            if (prediction > 0 and self.position > 0) or (prediction < 0 and self.position < 0):
                reward += 0.1  # Small bonus for alignment
        
        return reward
    
    def render(self, mode='human'):
        """Render environment state"""
        if self.current_step == 0:
            return
        
        print(f"Step: {self.current_step}/{self.max_steps}")
        print(f"Portfolio Value: ${self.portfolio_value:.2f}")
        print(f"Position: {self.position:.2f}")
        print(f"Total Return: {(self.portfolio_value/self.initial_capital - 1)*100:.2f}%")


class PortfolioManager:
    """
    RL-based Portfolio Manager
    Uses PPO for continuous learning and trading
    """
    
    def __init__(self,
                 initial_capital: float = 10000.0,
                 transaction_cost: float = 0.001,
                 model_path: Optional[str] = None):
        """
        Initialize Portfolio Manager
        
        Args:
            initial_capital: Starting capital
            transaction_cost: Transaction cost as fraction (0.001 = 0.1%)
            model_path: Path to load pre-trained model
        """
        self.initial_capital = initial_capital
        self.transaction_cost = transaction_cost
        self.model_path = model_path
        
        # Create environment
        self.env = TradingEnvironment(
            initial_capital=initial_capital,
            transaction_cost=transaction_cost
        )
        
        # Create PPO agent
        if model_path and torch.cuda.is_available():
            try:
                self.agent = PPO.load(model_path, env=self.env)
                logger.info(f"Loaded pre-trained model from {model_path}")
            except:
                self.agent = self._create_agent()
                logger.info("Created new PPO agent (GPU)")
        else:
            self.agent = self._create_agent()
            logger.info("Created new PPO agent")
        
        # Portfolio state
        self.portfolio_history = []
        self.trade_history = []
        self.current_position = 0.0
    
    def _create_agent(self) -> PPO:
        """Create new PPO agent"""
        return PPO(
            "MlpPolicy",
            self.env,
            learning_rate=3e-4,
            n_steps=2048,
            batch_size=64,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            verbose=0,
            device='auto'  # Use GPU if available
        )
    
    def train(self,
             prices: np.ndarray,
             predictions: np.ndarray,
             uncertainties: np.ndarray,
             volatilities: np.ndarray,
             regimes: np.ndarray,
             timestamps: List[datetime],
             total_timesteps: int = 10000) -> Dict:
        """
        Train the RL agent
        
        Args:
            prices: Historical prices
            predictions: Model predictions
            uncertainties: Prediction uncertainties
            volatilities: Volatilities
            regimes: Market regimes
            timestamps: List of datetime objects for historical data
            total_timesteps: Training timesteps
            
        Returns:
            Training results
        """
        logger.info(f"Training PPO agent for {total_timesteps} timesteps...")
        
        # Set environment data
        self.env.set_data(prices, predictions, uncertainties, volatilities, regimes, timestamps)
        
        # Train
        self.agent.learn(total_timesteps=total_timesteps, reset_num_timesteps=False)
        
        # Evaluate
        results = self.evaluate(prices, predictions, uncertainties, volatilities, regimes, timestamps)
        
        logger.info(f"Training complete. Final return: {results['total_return']:.2f}%")
        
        return results
    
    def evaluate(self,
                prices: np.ndarray,
                predictions: np.ndarray,
                uncertainties: np.ndarray,
                volatilities: np.ndarray,
                regimes: np.ndarray,
                timestamps: List[datetime]) -> Dict:
        """Evaluate agent performance"""
        self.env.set_data(prices, predictions, uncertainties, volatilities, regimes, timestamps)
        
        obs, _ = self.env.reset()
        done = False
        total_reward = 0.0
        
        while not done:
            action, _ = self.agent.predict(obs, deterministic=True)
            obs, reward, done, _, _ = self.env.step(action)
            total_reward += reward
        
        final_value = self.env.portfolio_value
        total_return = (final_value / self.initial_capital - 1) * 100
        
        return {
            'final_portfolio_value': final_value,
            'total_return': total_return,
            'total_reward': total_reward,
            'num_trades': len(self.env.trade_history),
            'trade_history': self.env.trade_history
        }
    
    def get_action(self,
                  portfolio_value: float,
                  position: float,
                  prediction: float,
                  uncertainty: float,
                  volatility: float,
                  regime: int) -> Tuple[int, float]:
        """
        Get trading action for current state
        
        Returns:
            (action_id, target_position)
        """
        # Create observation
        portfolio_norm = portfolio_value / self.initial_capital
        regime_one_hot = np.zeros(3)
        if 0 <= regime < 3:
            regime_one_hot[int(regime)] = 1.0
        
        obs = np.array([
            portfolio_norm,
            position,
            prediction,
            uncertainty,
            volatility,
            regime_one_hot[0],
            regime_one_hot[1],
            regime_one_hot[2]
        ], dtype=np.float32)
        
        # Get action from agent
        action, _ = self.agent.predict(obs, deterministic=True)
        
        # Map to position
        action_map = {0: -1.0, 1: -0.5, 2: 0.0, 3: 0.5, 4: 1.0}
        target_position = action_map[int(action)]
        
        return int(action), target_position
    
    def save(self, path: str):
        """Save trained agent"""
        self.agent.save(path)
        logger.info(f"Saved agent to {path}")
    
    def get_portfolio_summary(self) -> Dict:
        """Get current portfolio summary"""
        return {
            'initial_capital': self.initial_capital,
            'current_value': self.env.portfolio_value if hasattr(self.env, 'portfolio_value') else self.initial_capital,
            'current_position': self.current_position,
            'total_trades': len(self.trade_history),
            'transaction_cost_pct': self.transaction_cost * 100
        }
    
    def get_portfolio_performance_metrics(self, risk_free_rate: float = 0.0) -> Dict:
        """
        Calculate and return comprehensive portfolio performance metrics.

        Args:
            risk_free_rate: Annualized risk-free rate (e.g., 0.02 for 2%).

        Returns:
            A dictionary containing total return, annualized return, volatility, and Sharpe ratio.
        """
        if not self.env.portfolio_value_history or len(self.env.portfolio_value_history) < 2:
            return {
                'total_return': 0.0,
                'annualized_return': 0.0,
                'volatility': 0.0,
                'sharpe_ratio': 0.0,
                'num_data_points': len(self.env.portfolio_value_history)
            }

        portfolio_values = np.array(self.env.portfolio_value_history)
        returns = (portfolio_values[1:] - portfolio_values[:-1]) / portfolio_values[:-1]

        # Total Return
        total_return = (portfolio_values[-1] / portfolio_values[0] - 1) * 100

        # Annualized Return (assuming daily data for now, need actual time period for accuracy)
        # For simplicity, if we have N daily data points, we can annualize roughly.
        num_days = len(portfolio_values) -1
        if num_days > 0:
            annualization_factor = 252 / num_days # Approx trading days in a year
            annualized_return = ((1 + (total_return/100)) ** annualization_factor - 1) * 100
        else:
            annualized_return = 0.0

        # Volatility (Annualized Standard Deviation of Returns)
        daily_volatility = np.std(returns)
        annualized_volatility = daily_volatility * np.sqrt(252) * 100 # Assuming 252 trading days

        # Sharpe Ratio (assuming risk_free_rate is annualized)
        if annualized_volatility > 0:
            sharpe_ratio = (annualized_return - risk_free_rate * 100) / annualized_volatility
        else:
            sharpe_ratio = 0.0

        return {
            'total_return': total_return,
            'annualized_return': annualized_return,
            'volatility': annualized_volatility,
            'sharpe_ratio': sharpe_ratio,
            'num_data_points': len(portfolio_values)
        }

    def get_portfolio_history(self) -> List[Dict]:
        """
        Get the history of portfolio values over time.
        """
        return [{'timestamp': self.env.timestamps[i] if len(self.env.timestamps) > i else None, 
                 'portfolio_value': val} 
                for i, val in enumerate(self.env.portfolio_value_history)]


if __name__ == "__main__":
    # Example usage
    print("="*70)
    print("Portfolio Manager - Reinforcement Learning")
    print("="*70)
    
    # Create synthetic data
    np.random.seed(42)
    n_steps = 100
    
    prices = 100 + np.cumsum(np.random.randn(n_steps) * 2)
    predictions = np.random.randn(n_steps) * 0.02  # Small predictions
    uncertainties = np.abs(np.random.randn(n_steps) * 0.01)
    volatilities = np.abs(np.random.randn(n_steps) * 0.015)
    regimes = np.random.randint(0, 3, n_steps)
    
    # Create timestamps for the synthetic data
    timestamps = [datetime.now() - timedelta(days=n_steps - 1 - i) for i in range(n_steps)]
    
    # Initialize manager
    manager = PortfolioManager(initial_capital=10000.0)
    
    # Train
    print("\n🔧 Training RL agent...")
    results = manager.train(
        prices, predictions, uncertainties, volatilities, regimes, timestamps,
        total_timesteps=5000
    )
    
    print(f"\n📊 Training Results:")
    print(f"  Initial Capital: ${manager.initial_capital:.2f}")
    print(f"  Final Portfolio: ${results['final_portfolio_value']:.2f}")
    print(f"  Total Return: {results['total_return']:.2f}%")
    print(f"  Number of Trades: {results['num_trades']}")
    
    # Test action
    print(f"\n🎯 Test Action:")
    action, position = manager.get_action(
        portfolio_value=10500,
        position=0.0,
        prediction=0.02,
        uncertainty=0.01,
        volatility=0.015,
        regime=1
    )
    print(f"  Recommended action: {['Strong Sell', 'Sell', 'Hold', 'Buy', 'Strong Buy'][action]}")
    print(f"  Target position: {position:.2f}")

    # Get and print portfolio performance metrics
    print(f"\n📈 Portfolio Performance Metrics:")
    metrics = manager.get_portfolio_performance_metrics()
    for metric, value in metrics.items():
        print(f"  {metric.replace('_', ' ').title()}: {value:.2f}")

    # Get and print portfolio history (sample a few points)
    print(f"\n📜 Portfolio History (last 5 points):")
    history = manager.get_portfolio_history()
    for entry in history[-5:]:
        print(f"  Date: {entry['timestamp'].strftime('%Y-%m-%d')}, Value: ${entry['portfolio_value']:.2f}")
