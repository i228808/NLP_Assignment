"""
RL-Based Portfolio Management Service
Uses Proximal Policy Optimization (PPO) for trading decisions
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Dict, List, Tuple, Optional
import logging
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from collections import deque

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TradingEnvironment(gym.Env):
    """
    Trading environment for RL agent
    """
    
    def __init__(self, 
                 prices: np.ndarray,
                 predictions: np.ndarray,
                 prediction_confidence: np.ndarray,
                 features: np.ndarray,
                 initial_capital: float = 10000.0,
                 transaction_cost: float = 0.001,
                 max_position: float = 1.0):
        """
        Initialize trading environment
        
        Args:
            prices: Historical prices
            predictions: Price predictions
            prediction_confidence: Confidence scores
            features: Additional features (volatility, regime, etc.)
            initial_capital: Starting capital
            transaction_cost: Transaction cost as fraction
            max_position: Maximum position size (1.0 = 100% of capital)
        """
        super(TradingEnvironment, self).__init__()
        
        self.prices = prices
        self.predictions = predictions
        self.prediction_confidence = prediction_confidence
        self.features = features
        self.initial_capital = initial_capital
        self.transaction_cost = transaction_cost
        self.max_position = max_position
        
        # State: [capital, position, price, prediction, confidence, volatility, ...]
        state_dim = 3 + features.shape[1]  # capital, position, price + features
        
        self.observation_space = spaces.Box(
            low=-np.inf, 
            high=np.inf, 
            shape=(state_dim,), 
            dtype=np.float32
        )
        
        # Action: continuous [-1, 1] where -1=sell all, 0=hold, 1=buy all
        self.action_space = spaces.Box(
            low=-1.0, 
            high=1.0, 
            shape=(1,), 
            dtype=np.float32
        )
        
        self.reset()
    
    def reset(self, seed=None, options=None):
        """Reset environment"""
        super().reset(seed=seed)
        
        self.current_step = 0
        self.capital = self.initial_capital
        self.position = 0.0  # Number of shares
        self.portfolio_value = self.initial_capital
        
        self.trade_history = []
        self.portfolio_history = [self.initial_capital]
        
        return self._get_observation(), {}
    
    def _get_observation(self) -> np.ndarray:
        """Get current observation"""
        
        if self.current_step >= len(self.prices):
            self.current_step = len(self.prices) - 1
        
        price = self.prices[self.current_step]
        
        # Normalize features
        capital_norm = self.capital / self.initial_capital
        position_norm = self.position * price / self.initial_capital if self.initial_capital > 0 else 0
        price_norm = price / self.prices[0] if self.prices[0] > 0 else 1.0
        
        obs = np.array([
            capital_norm,
            position_norm,
            price_norm,
            *self.features[self.current_step]
        ], dtype=np.float32)
        
        return obs
    
    def step(self, action: np.ndarray):
        """Execute one step"""
        
        action = float(action[0])
        current_price = self.prices[self.current_step]
        
        # Execute trade
        reward = self._execute_trade(action, current_price)
        
        # Move to next step
        self.current_step += 1
        
        # Check if done
        done = self.current_step >= len(self.prices) - 1
        
        # Update portfolio value
        self.portfolio_value = self.capital + self.position * current_price
        self.portfolio_history.append(self.portfolio_value)
        
        # Get next observation
        obs = self._get_observation()
        
        return obs, reward, done, False, {}
    
    def _execute_trade(self, action: float, price: float) -> float:
        """
        Execute trade and calculate reward
        
        Args:
            action: Trading action [-1, 1]
            price: Current price
            
        Returns:
            Reward value
        """
        
        prev_portfolio_value = self.capital + self.position * price
        
        # Calculate desired position change
        max_shares = (self.capital / price) if price > 0 else 0
        desired_position_change = action * max_shares * self.max_position
        
        # Execute trade
        if desired_position_change > 0:  # Buy
            shares_to_buy = min(desired_position_change, max_shares)
            cost = shares_to_buy * price * (1 + self.transaction_cost)
            
            if cost <= self.capital:
                self.position += shares_to_buy
                self.capital -= cost
                
                self.trade_history.append({
                    'step': self.current_step,
                    'action': 'buy',
                    'shares': shares_to_buy,
                    'price': price
                })
        
        elif desired_position_change < 0:  # Sell
            shares_to_sell = min(-desired_position_change, self.position)
            revenue = shares_to_sell * price * (1 - self.transaction_cost)
            
            if shares_to_sell > 0:
                self.position -= shares_to_sell
                self.capital += revenue
                
                self.trade_history.append({
                    'step': self.current_step,
                    'action': 'sell',
                    'shares': shares_to_sell,
                    'price': price
                })
        
        # Calculate reward (change in portfolio value)
        new_portfolio_value = self.capital + self.position * price
        reward = (new_portfolio_value - prev_portfolio_value) / prev_portfolio_value
        
        # Risk-adjusted reward (Sharpe ratio component)
        if len(self.portfolio_history) > 1:
            returns = np.diff(self.portfolio_history) / self.portfolio_history[:-1]
            if len(returns) > 10:
                sharpe = np.mean(returns) / (np.std(returns) + 1e-8)
                reward += 0.1 * sharpe  # Add Sharpe ratio bonus
        
        return reward


class RLPortfolioManager:
    """
    RL-based portfolio manager using PPO
    """
    
    def __init__(self,
                 initial_capital: float = 10000.0,
                 transaction_cost: float = 0.001,
                 max_position: float = 0.3,
                 learning_rate: float = 0.0003):
        """
        Initialize RL portfolio manager
        
        Args:
            initial_capital: Starting capital
            transaction_cost: Transaction cost
            max_position: Maximum position size
            learning_rate: PPO learning rate
        """
        self.initial_capital = initial_capital
        self.transaction_cost = transaction_cost
        self.max_position = max_position
        self.learning_rate = learning_rate
        
        self.agent = None
        self.env = None
        self.training_history = []
        
    def create_environment(self,
                          prices: np.ndarray,
                          predictions: np.ndarray,
                          confidence: np.ndarray,
                          features: np.ndarray):
        """Create trading environment"""
        
        self.env = TradingEnvironment(
            prices=prices,
            predictions=predictions,
            prediction_confidence=confidence,
            features=features,
            initial_capital=self.initial_capital,
            transaction_cost=self.transaction_cost,
            max_position=self.max_position
        )
        
        return self.env
    
    def train(self,
              prices: np.ndarray,
              predictions: np.ndarray,
              confidence: np.ndarray,
              features: np.ndarray,
              timesteps: int = 10000) -> Dict:
        """
        Train RL agent
        
        Args:
            prices: Historical prices
            predictions: Price predictions
            confidence: Prediction confidence
            features: Additional features
            timesteps: Number of training timesteps
            
        Returns:
            Training statistics
        """
        
        # Create environment
        env = self.create_environment(prices, predictions, confidence, features)
        vec_env = DummyVecEnv([lambda: env])
        
        # Create or use existing agent
        if self.agent is None:
            self.agent = PPO(
                "MlpPolicy",
                vec_env,
                learning_rate=self.learning_rate,
                n_steps=2048,
                batch_size=64,
                n_epochs=10,
                gamma=0.99,
                gae_lambda=0.95,
                clip_range=0.2,
                verbose=1
            )
        
        # Train
        logger.info(f"Training RL agent for {timesteps} timesteps...")
        self.agent.learn(total_timesteps=timesteps, reset_num_timesteps=False)
        
        # Evaluate
        eval_results = self.evaluate(prices, predictions, confidence, features)
        
        self.training_history.append({
            'timesteps': timesteps,
            'final_portfolio_value': eval_results['final_portfolio_value'],
            'total_return': eval_results['total_return']
        })
        
        logger.info(f"Training complete. Final portfolio value: ${eval_results['final_portfolio_value']:.2f}")
        
        return eval_results
    
    def predict_action(self, observation: np.ndarray) -> float:
        """
        Predict trading action for given observation
        
        Args:
            observation: Current state observation
            
        Returns:
            Trading action
        """
        if self.agent is None:
            logger.warning("Agent not trained yet")
            return 0.0  # Hold
        
        action, _ = self.agent.predict(observation, deterministic=True)
        return float(action[0])
    
    def evaluate(self,
                 prices: np.ndarray,
                 predictions: np.ndarray,
                 confidence: np.ndarray,
                 features: np.ndarray) -> Dict:
        """
        Evaluate agent performance
        
        Args:
            prices: Historical prices
            predictions: Price predictions
            confidence: Prediction confidence
            features: Additional features
            
        Returns:
            Evaluation metrics
        """
        
        if self.agent is None:
            logger.warning("Agent not trained yet")
            return {}
        
        # Create environment
        env = self.create_environment(prices, predictions, confidence, features)
        
        # Run episode
        obs, _ = env.reset()
        done = False
        
        while not done:
            action, _ = self.agent.predict(obs, deterministic=True)
            obs, reward, done, truncated, info = env.step(action)
            done = done or truncated
        
        # Calculate metrics
        portfolio_history = np.array(env.portfolio_history)
        returns = np.diff(portfolio_history) / portfolio_history[:-1]
        
        total_return = (portfolio_history[-1] - portfolio_history[0]) / portfolio_history[0] * 100
        
        sharpe_ratio = np.mean(returns) / (np.std(returns) + 1e-8) * np.sqrt(252)  # Annualized
        
        # Max drawdown
        cumulative = np.maximum.accumulate(portfolio_history)
        drawdowns = (portfolio_history - cumulative) / cumulative
        max_drawdown = np.min(drawdowns) * 100
        
        # Win rate
        winning_trades = sum(1 for t in env.trade_history if t.get('profit', 0) > 0)
        win_rate = (winning_trades / len(env.trade_history) * 100) if env.trade_history else 0
        
        return {
            'final_portfolio_value': portfolio_history[-1],
            'total_return': total_return,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'win_rate': win_rate,
            'num_trades': len(env.trade_history),
            'portfolio_history': portfolio_history.tolist()
        }
    
    def backtest(self,
                 prices: np.ndarray,
                 predictions: np.ndarray,
                 confidence: np.ndarray,
                 features: np.ndarray) -> Dict:
        """
        Backtest trading strategy
        
        Args:
            prices: Historical prices
            predictions: Price predictions
            confidence: Prediction confidence
            features: Additional features
            
        Returns:
            Backtest results
        """
        return self.evaluate(prices, predictions, confidence, features)
    
    def save(self, path: str):
        """Save agent"""
        if self.agent:
            self.agent.save(path)
            logger.info(f"Agent saved to {path}")
    
    def load(self, path: str):
        """Load agent"""
        try:
            self.agent = PPO.load(path)
            logger.info(f"Agent loaded from {path}")
        except Exception as e:
            logger.error(f"Error loading agent: {e}")


class PortfolioAnalytics:
    """Analytics for portfolio performance"""
    
    @staticmethod
    def calculate_metrics(portfolio_history: np.ndarray, 
                         initial_capital: float) -> Dict:
        """Calculate comprehensive portfolio metrics"""
        
        if len(portfolio_history) < 2:
            return {}
        
        returns = np.diff(portfolio_history) / portfolio_history[:-1]
        
        # Total return
        total_return = (portfolio_history[-1] - initial_capital) / initial_capital * 100
        
        # Annualized return
        n_days = len(portfolio_history)
        annualized_return = ((portfolio_history[-1] / initial_capital) ** (252 / n_days) - 1) * 100
        
        # Volatility
        volatility = np.std(returns) * np.sqrt(252) * 100
        
        # Sharpe ratio
        sharpe = (np.mean(returns) / (np.std(returns) + 1e-8)) * np.sqrt(252)
        
        # Max drawdown
        cumulative = np.maximum.accumulate(portfolio_history)
        drawdowns = (portfolio_history - cumulative) / cumulative
        max_drawdown = np.min(drawdowns) * 100
        
        # Calmar ratio
        calmar = annualized_return / abs(max_drawdown) if max_drawdown != 0 else 0
        
        return {
            'total_return': total_return,
            'annualized_return': annualized_return,
            'volatility': volatility,
            'sharpe_ratio': sharpe,
            'max_drawdown': max_drawdown,
            'calmar_ratio': calmar
        }

