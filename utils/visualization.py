"""
Visualization utilities
"""
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from typing import Dict, List


def plot_predictions_vs_actual(actual: np.ndarray, 
                               predicted: np.ndarray,
                               title: str = "Predictions vs Actual"):
    """Plot predictions against actual values"""
    
    plt.figure(figsize=(12, 6))
    
    plt.plot(actual, label='Actual', linewidth=2)
    plt.plot(predicted, label='Predicted', linewidth=2, linestyle='--')
    
    plt.xlabel('Time')
    plt.ylabel('Value')
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    return plt.gcf()


def plot_error_distribution(errors: np.ndarray, title: str = "Error Distribution"):
    """Plot error distribution"""
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    # Histogram
    axes[0].hist(errors, bins=50, edgecolor='black', alpha=0.7)
    axes[0].set_xlabel('Error')
    axes[0].set_ylabel('Frequency')
    axes[0].set_title('Error Histogram')
    axes[0].grid(True, alpha=0.3)
    
    # Box plot
    axes[1].boxplot(errors)
    axes[1].set_ylabel('Error')
    axes[1].set_title('Error Box Plot')
    axes[1].grid(True, alpha=0.3)
    
    plt.suptitle(title)
    plt.tight_layout()
    
    return fig


def plot_model_comparison(model_metrics: pd.DataFrame, 
                         metric: str = 'mae',
                         title: str = "Model Comparison"):
    """Plot model performance comparison"""
    
    plt.figure(figsize=(10, 6))
    
    if metric in model_metrics.columns:
        model_metrics[metric].plot(kind='bar', color='steelblue', edgecolor='black')
        plt.ylabel(metric.upper())
        plt.xlabel('Model')
        plt.title(title)
        plt.xticks(rotation=45)
        plt.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
    
    return plt.gcf()


def plot_portfolio_performance(portfolio_history: np.ndarray,
                               benchmark: np.ndarray = None,
                               title: str = "Portfolio Performance"):
    """Plot portfolio performance"""
    
    plt.figure(figsize=(12, 6))
    
    plt.plot(portfolio_history, label='Portfolio', linewidth=2)
    
    if benchmark is not None:
        plt.plot(benchmark, label='Benchmark', linewidth=2, linestyle='--')
    
    plt.xlabel('Time')
    plt.ylabel('Portfolio Value ($)')
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    return plt.gcf()


def plot_metrics_over_time(metrics_history: Dict[str, List[float]],
                          title: str = "Metrics Over Time"):
    """Plot metrics evolution over time"""
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    
    metrics = ['mae', 'rmse', 'mape', 'directional_accuracy']
    colors = ['blue', 'red', 'green', 'purple']
    
    for i, (metric, color) in enumerate(zip(metrics, colors)):
        if metric in metrics_history:
            axes[i].plot(metrics_history[metric], color=color, linewidth=2)
            axes[i].set_xlabel('Time')
            axes[i].set_ylabel(metric.upper())
            axes[i].set_title(f'{metric.upper()} Over Time')
            axes[i].grid(True, alpha=0.3)
    
    plt.suptitle(title, fontsize=14)
    plt.tight_layout()
    
    return fig

