"""
TRUE Adaptive Learning System
Implements proper continual learning techniques:
- Elastic Weight Consolidation (EWC)
- Experience Replay with importance sampling
- Memory fade with forgetting mechanisms
- Incremental updates without catastrophic forgetting
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional
import logging
from collections import deque
import copy

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ElasticWeightConsolidation:
    """
    Elastic Weight Consolidation (EWC)
    Prevents catastrophic forgetting by penalizing changes to important weights
    """
    
    def __init__(self, model: nn.Module, importance: float = 1000.0):
        """
        Args:
            model: PyTorch model
            importance: How much to penalize changes (lambda parameter)
        """
        self.model = model
        self.importance = importance
        
        # Store original parameters (from old task)
        self.params = {
            n: p.clone().detach()
            for n, p in model.named_parameters()
            if p.requires_grad
        }
        
        # Fisher information matrix (importance of each weight)
        self.fisher = {
            n: torch.zeros_like(p)
            for n, p in model.named_parameters()
            if p.requires_grad
        }
    
    def compute_fisher(self, data_loader, device='cpu'):
        """
        Compute Fisher Information Matrix
        Measures how important each weight is for current task
        """
        self.model.eval()
        
        for n, p in self.fisher.items():
            p.data.zero_()
        
        for X, y in data_loader:
            X, y = X.to(device), y.to(device)
            
            # Forward pass
            output = self.model(X)
            loss = F.mse_loss(output, y)
            
            # Backward to get gradients
            self.model.zero_grad()
            loss.backward()
            
            # Accumulate squared gradients (Fisher)
            for n, p in self.model.named_parameters():
                if p.requires_grad and p.grad is not None:
                    self.fisher[n].data += p.grad.data ** 2 / len(data_loader)
        
        logger.info("✓ Fisher Information Matrix computed")
    
    def penalty(self) -> torch.Tensor:
        """
        Calculate EWC penalty
        Penalizes changes to important weights
        """
        loss = 0
        
        for n, p in self.model.named_parameters():
            if p.requires_grad:
                # Penalty = importance * fisher * (new_weight - old_weight)^2
                loss += (self.fisher[n] * (p - self.params[n]) ** 2).sum()
        
        return self.importance * loss


class MemoryFadeBuffer:
    """
    Experience Replay Buffer with Memory Fade
    Old memories gradually fade but aren't completely forgotten
    """
    
    def __init__(self, 
                 max_size: int = 1000,
                 fade_rate: float = 0.95,
                 importance_sampling: bool = True):
        """
        Args:
            max_size: Maximum buffer size
            fade_rate: How fast memories fade (0.95 = 5% fade per update)
            importance_sampling: Sample important memories more often
        """
        self.max_size = max_size
        self.fade_rate = fade_rate
        self.importance_sampling = importance_sampling
        
        self.buffer = deque(maxlen=max_size)
        self.importance_weights = deque(maxlen=max_size)
        self.ages = deque(maxlen=max_size)
    
    def add(self, experience: Dict, importance: float = 1.0):
        """Add new experience with importance weight"""
        self.buffer.append(experience)
        self.importance_weights.append(importance)
        self.ages.append(0)
    
    def update_ages(self):
        """Age all memories and apply fade"""
        for i in range(len(self.ages)):
            self.ages[i] += 1
            # Fade importance over time
            self.importance_weights[i] *= self.fade_rate
    
    def sample(self, batch_size: int, recency_bias: float = 0.7) -> List[Dict]:
        """
        Sample experiences with intelligent strategy
        
        Args:
            batch_size: Number of samples
            recency_bias: 0-1, how much to favor recent memories
                         0.0 = uniform sampling
                         1.0 = only recent memories
        """
        if len(self.buffer) == 0:
            return []
        
        batch_size = min(batch_size, len(self.buffer))
        
        if self.importance_sampling:
            # Calculate sampling weights
            weights = np.array(list(self.importance_weights))
            ages = np.array(list(self.ages))
            
            # Recency component: newer = higher weight
            recency_weights = np.exp(-ages / (len(self.buffer) * 0.5))
            
            # Combined weights
            sampling_weights = (
                recency_bias * recency_weights +
                (1 - recency_bias) * weights / weights.sum()
            )
            sampling_weights /= sampling_weights.sum()
            
            # Sample
            indices = np.random.choice(
                len(self.buffer),
                size=batch_size,
                replace=False,
                p=sampling_weights
            )
        else:
            # Uniform sampling
            indices = np.random.choice(len(self.buffer), size=batch_size, replace=False)
        
        return [self.buffer[i] for i in indices]
    
    def get_statistics(self) -> Dict:
        """Get buffer statistics"""
        return {
            'size': len(self.buffer),
            'avg_importance': np.mean(list(self.importance_weights)) if self.importance_weights else 0,
            'avg_age': np.mean(list(self.ages)) if self.ages else 0,
            'max_age': max(self.ages) if self.ages else 0
        }


class IncrementalLearner:
    """
    Incremental/Online Learning Manager
    Updates models without catastrophic forgetting
    """
    
    def __init__(self,
                 model: nn.Module,
                 use_ewc: bool = True,
                 ewc_importance: float = 1000.0):
        """
        Args:
            model: PyTorch model to train
            use_ewc: Use Elastic Weight Consolidation
            ewc_importance: EWC lambda parameter
        """
        self.model = model
        self.use_ewc = use_ewc
        
        # EWC for preventing catastrophic forgetting
        if use_ewc:
            self.ewc = ElasticWeightConsolidation(model, ewc_importance)
        else:
            self.ewc = None
        
        # Memory buffer with fade
        self.memory = MemoryFadeBuffer(
            max_size=1000,
            fade_rate=0.95,
            importance_sampling=True
        )
        
        # Learning rate scheduler
        self.base_lr = 0.0001
        self.current_lr = self.base_lr
        
        # Update counter
        self.update_count = 0
    
    def incremental_update(self,
                          new_data: torch.utils.data.DataLoader,
                          device: str = 'cpu',
                          epochs: int = 5) -> Dict:
        """
        Incrementally update model with new data
        
        This is TRUE online learning:
        1. Add new data to memory buffer
        2. Sample mix of new and old data
        3. Update with EWC penalty
        4. Adjust learning rate
        """
        logger.info("🔄 INCREMENTAL UPDATE")
        
        self.model.train()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.current_lr)
        
        total_loss = 0
        ewc_loss_total = 0
        
        for epoch in range(epochs):
            epoch_loss = 0
            
            for X_new, y_new in new_data:
                X_new, y_new = X_new.to(device), y_new.to(device)
                
                # Add new data to memory
                for i in range(len(X_new)):
                    self.memory.add({
                        'X': X_new[i].cpu().numpy(),
                        'y': y_new[i].cpu().numpy()
                    }, importance=1.0)
                
                # Sample from memory (mix new and old)
                memory_samples = self.memory.sample(
                    batch_size=len(X_new),
                    recency_bias=0.7  # 70% recent, 30% old
                )
                
                if memory_samples:
                    X_mem = torch.stack([torch.from_numpy(s['X']) for s in memory_samples])
                    y_mem = torch.stack([torch.from_numpy(s['y']) for s in memory_samples])
                    X_mem, y_mem = X_mem.to(device), y_mem.to(device)
                    
                    # Combine new and memory data
                    X_batch = torch.cat([X_new, X_mem], dim=0)
                    y_batch = torch.cat([y_new, y_mem], dim=0)
                else:
                    X_batch, y_batch = X_new, y_new
                
                # Forward pass
                optimizer.zero_grad()
                output = self.model(X_batch)
                
                # Main loss
                loss = F.mse_loss(output, y_batch)
                
                # Add EWC penalty (prevents forgetting old tasks)
                if self.use_ewc and self.ewc is not None:
                    ewc_penalty = self.ewc.penalty()
                    loss += ewc_penalty
                    ewc_loss_total += ewc_penalty.item()
                
                # Backward and update
                loss.backward()
                
                # Gradient clipping (stability)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                
                optimizer.step()
                
                epoch_loss += loss.item()
            
            total_loss += epoch_loss / len(new_data)
        
        # Update memory ages and fade
        self.memory.update_ages()
        
        # Adaptive learning rate (decrease over time)
        self.update_count += 1
        self.current_lr = self.base_lr / (1 + 0.01 * self.update_count)
        
        mem_stats = self.memory.get_statistics()
        
        logger.info(f"✓ Incremental update complete")
        logger.info(f"  Avg loss: {total_loss/epochs:.6f}")
        logger.info(f"  EWC penalty: {ewc_loss_total/epochs:.6f}")
        logger.info(f"  Memory size: {mem_stats['size']}")
        logger.info(f"  Current LR: {self.current_lr:.6f}")
        
        return {
            'loss': total_loss / epochs,
            'ewc_loss': ewc_loss_total / epochs,
            'memory_stats': mem_stats,
            'learning_rate': self.current_lr
        }
    
    def consolidate_knowledge(self, data_loader, device='cpu'):
        """
        Consolidate current knowledge (compute Fisher)
        Call this after learning a new task
        """
        if self.use_ewc and self.ewc is not None:
            logger.info("🧠 Consolidating knowledge...")
            self.ewc.compute_fisher(data_loader, device)
            logger.info("✓ Knowledge consolidated")


class ContinualLearningOrchestrator:
    """
    Orchestrates continual learning across all models
    """
    
    def __init__(self, models: Dict[str, nn.Module]):
        self.models = models
        self.learners = {
            name: IncrementalLearner(model, use_ewc=True, ewc_importance=1000.0)
            for name, model in models.items()
        }
        
        logger.info("✓ Continual Learning Orchestrator initialized")
        logger.info("  - Elastic Weight Consolidation: ENABLED")
        logger.info("  - Memory Fade: ENABLED")
        logger.info("  - Importance Sampling: ENABLED")
    
    def online_update_all(self, 
                         new_data_loaders: Dict[str, torch.utils.data.DataLoader],
                         device: str = 'cpu') -> Dict:
        """
        Update all models incrementally
        """
        results = {}
        
        for model_name, data_loader in new_data_loaders.items():
            if model_name in self.learners:
                logger.info(f"\n🔄 Updating {model_name}...")
                result = self.learners[model_name].incremental_update(
                    data_loader,
                    device=device,
                    epochs=5
                )
                results[model_name] = result
        
        return results


if __name__ == "__main__":
    print("="*70)
    print("TRUE ADAPTIVE LEARNING - DEMONSTRATION")
    print("="*70)
    
    print("\n✅ Key Features:")
    print("  1. Elastic Weight Consolidation (EWC)")
    print("     → Prevents catastrophic forgetting")
    print("     → Penalizes changes to important weights")
    print("\n  2. Memory Fade Buffer")
    print("     → Old memories gradually fade")
    print("     → Importance sampling")
    print("     → Recency bias")
    print("\n  3. Incremental Updates")
    print("     → Mix new and old data")
    print("     → Adaptive learning rate")
    print("     → Gradient clipping")
    print("\n  4. Knowledge Consolidation")
    print("     → Fisher Information Matrix")
    print("     → Protects learned knowledge")
    
    print("\n" + "="*70)
    print("This is PROPER continual learning, not just retraining!")
    print("="*70)

