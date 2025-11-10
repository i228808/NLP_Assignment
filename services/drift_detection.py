"""
Drift Detection Service
Implements elastic concept drift detection with multiple algorithms
"""
import numpy as np
from typing import Dict, List, Optional
import logging
from river import drift
from collections import deque

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ElasticDriftDetector:
    """
    Elastic drift detector that uses multiple algorithms and voting
    """
    
    def __init__(self, 
                 min_detectors_agree: int = 2,
                 adwin_delta: float = 0.002,
                 page_hinkley_threshold: float = 50.0):
        """
        Initialize drift detector
        
        Args:
            min_detectors_agree: Minimum number of detectors that must agree
            adwin_delta: Delta parameter for ADWIN
            page_hinkley_threshold: Threshold for Page-Hinkley test
        """
        self.min_detectors_agree = min_detectors_agree
        
        # Initialize multiple drift detectors
        self.detectors = {
            'adwin': drift.ADWIN(delta=adwin_delta),
            'page_hinkley': drift.PageHinkley(threshold=page_hinkley_threshold),
            'ddm': drift.DDM()
        }
        
        self.drift_history = []
        self.error_history = deque(maxlen=1000)
        self.warning_count = 0
        
    def update(self, error: float) -> Dict:
        """
        Update all detectors with new error value
        
        Args:
            error: Prediction error
            
        Returns:
            Dictionary with drift detection results
        """
        self.error_history.append(error)
        
        drift_detected = []
        warning_detected = []
        
        for name, detector in self.detectors.items():
            try:
                # Update detector
                detector.update(error)
                
                # Check for drift
                if hasattr(detector, 'drift_detected') and detector.drift_detected:
                    drift_detected.append(name)
                    logger.info(f"Drift detected by {name}")
                
                # Check for warning
                if hasattr(detector, 'warning_detected') and detector.warning_detected:
                    warning_detected.append(name)
                    
            except Exception as e:
                logger.error(f"Error updating {name} detector: {e}")
        
        # Determine if drift should be triggered
        drift_triggered = len(drift_detected) >= self.min_detectors_agree
        
        if warning_detected:
            self.warning_count += 1
        else:
            self.warning_count = 0
        
        result = {
            'drift_detected': drift_triggered,
            'detectors_agreeing': drift_detected,
            'warnings': warning_detected,
            'warning_count': self.warning_count,
            'recent_error_mean': np.mean(list(self.error_history)[-100:]) if self.error_history else 0,
            'recent_error_std': np.std(list(self.error_history)[-100:]) if self.error_history else 0
        }
        
        if drift_triggered:
            self.drift_history.append({
                'timestamp': len(self.error_history),
                'detectors': drift_detected,
                'error': error
            })
            # Reset detectors after drift
            self._reset_detectors()
        
        return result
    
    def _reset_detectors(self):
        """Reset all detectors after drift is handled"""
        self.detectors = {
            'adwin': drift.ADWIN(delta=self.detectors['adwin'].delta),
            'page_hinkley': drift.PageHinkley(threshold=50.0),
            'ddm': drift.DDM()
        }
        logger.info("All drift detectors reset")
    
    def get_drift_statistics(self) -> Dict:
        """Get statistics about drift detection history"""
        return {
            'total_drifts': len(self.drift_history),
            'drift_events': self.drift_history[-10:],  # Last 10 drifts
            'average_error': np.mean(list(self.error_history)) if self.error_history else 0,
            'error_trend': self._calculate_error_trend()
        }
    
    def _calculate_error_trend(self) -> str:
        """Calculate trend in recent errors"""
        if len(self.error_history) < 50:
            return "insufficient_data"
        
        recent = list(self.error_history)[-50:]
        older = list(self.error_history)[-100:-50] if len(self.error_history) >= 100 else recent
        
        recent_mean = np.mean(recent)
        older_mean = np.mean(older)
        
        if recent_mean > older_mean * 1.1:
            return "increasing"
        elif recent_mean < older_mean * 0.9:
            return "decreasing"
        else:
            return "stable"


class PerformanceMonitor:
    """
    Monitor model performance and trigger retraining
    """
    
    def __init__(self, 
                 performance_window: int = 100,
                 degradation_threshold: float = 0.15):
        """
        Initialize performance monitor
        
        Args:
            performance_window: Window for calculating performance metrics
            degradation_threshold: Threshold for performance degradation
        """
        self.performance_window = performance_window
        self.degradation_threshold = degradation_threshold
        
        self.errors = deque(maxlen=performance_window * 2)
        self.baseline_performance = None
        
    def update(self, error: float):
        """Update with new error"""
        self.errors.append(error)
        
        # Set baseline after sufficient data
        if self.baseline_performance is None and len(self.errors) >= self.performance_window:
            self.baseline_performance = np.mean(list(self.errors)[:self.performance_window])
            logger.info(f"Baseline performance set: {self.baseline_performance:.6f}")
    
    def check_degradation(self) -> bool:
        """
        Check if performance has degraded significantly
        
        Returns:
            True if retraining is recommended
        """
        if self.baseline_performance is None or len(self.errors) < self.performance_window:
            return False
        
        recent_performance = np.mean(list(self.errors)[-self.performance_window:])
        
        # Check if performance degraded by more than threshold
        degradation = (recent_performance - self.baseline_performance) / self.baseline_performance
        
        if degradation > self.degradation_threshold:
            logger.warning(f"Performance degradation detected: {degradation:.2%}")
            return True
        
        return False
    
    def get_metrics(self) -> Dict:
        """Get current performance metrics"""
        if not self.errors:
            return {}
        
        recent = list(self.errors)[-self.performance_window:] if len(self.errors) >= self.performance_window else list(self.errors)
        
        return {
            'current_error': self.errors[-1] if self.errors else 0,
            'recent_mean_error': np.mean(recent),
            'recent_std_error': np.std(recent),
            'baseline_error': self.baseline_performance,
            'degradation': ((np.mean(recent) - self.baseline_performance) / self.baseline_performance * 100) 
                          if self.baseline_performance else 0
        }


class AdaptiveRetrainingScheduler:
    """
    Scheduler that determines when to retrain models
    """
    
    def __init__(self,
                 min_samples_between_training: int = 100,
                 max_samples_between_training: int = 1000):
        """
        Initialize retraining scheduler
        
        Args:
            min_samples_between_training: Minimum samples before retraining
            max_samples_between_training: Maximum samples before forced retraining
        """
        self.min_samples = min_samples_between_training
        self.max_samples = max_samples_between_training
        
        self.samples_since_training = 0
        self.total_trainings = 0
        self.training_history = []
        
    def should_retrain(self, 
                       drift_detected: bool,
                       performance_degraded: bool,
                       force: bool = False) -> bool:
        """
        Determine if model should be retrained
        
        Args:
            drift_detected: Whether drift was detected
            performance_degraded: Whether performance degraded
            force: Force retraining regardless of other factors
            
        Returns:
            True if retraining is recommended
        """
        self.samples_since_training += 1
        
        # Force retrain if requested
        if force:
            return self._trigger_retrain("forced")
        
        # Force retrain if max samples reached
        if self.samples_since_training >= self.max_samples:
            return self._trigger_retrain("max_samples_reached")
        
        # Don't retrain if min samples not reached
        if self.samples_since_training < self.min_samples:
            return False
        
        # Retrain if drift detected
        if drift_detected:
            return self._trigger_retrain("drift_detected")
        
        # Retrain if performance degraded
        if performance_degraded:
            return self._trigger_retrain("performance_degraded")
        
        return False
    
    def _trigger_retrain(self, reason: str) -> bool:
        """Trigger retraining and log"""
        self.total_trainings += 1
        self.training_history.append({
            'training_number': self.total_trainings,
            'samples_since_last': self.samples_since_training,
            'reason': reason
        })
        
        logger.info(f"Retraining triggered (#{self.total_trainings}): {reason} "
                   f"after {self.samples_since_training} samples")
        
        self.samples_since_training = 0
        return True
    
    def get_statistics(self) -> Dict:
        """Get retraining statistics"""
        return {
            'total_trainings': self.total_trainings,
            'samples_since_last_training': self.samples_since_training,
            'recent_training_history': self.training_history[-5:]
        }


class ComprehensiveDriftDetectionSystem:
    """
    Complete drift detection system combining all components
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize complete drift detection system
        
        Args:
            config: Configuration dictionary
        """
        config = config or {}
        
        self.drift_detector = ElasticDriftDetector(
            min_detectors_agree=config.get('min_detectors_agree', 2),
            adwin_delta=config.get('adwin_delta', 0.002),
            page_hinkley_threshold=config.get('page_hinkley_threshold', 50.0)
        )
        
        self.performance_monitor = PerformanceMonitor(
            performance_window=config.get('performance_window', 100),
            degradation_threshold=config.get('degradation_threshold', 0.15)
        )
        
        self.retraining_scheduler = AdaptiveRetrainingScheduler(
            min_samples_between_training=config.get('min_samples_between_training', 100),
            max_samples_between_training=config.get('max_samples_between_training', 1000)
        )
        
    def update(self, error: float) -> Dict:
        """
        Update system with new prediction error
        
        Args:
            error: Prediction error
            
        Returns:
            Dictionary with recommendations
        """
        # Update drift detector
        drift_result = self.drift_detector.update(error)
        
        # Update performance monitor
        self.performance_monitor.update(error)
        performance_degraded = self.performance_monitor.check_degradation()
        
        # Check if retraining needed
        should_retrain = self.retraining_scheduler.should_retrain(
            drift_detected=drift_result['drift_detected'],
            performance_degraded=performance_degraded
        )
        
        return {
            'should_retrain': should_retrain,
            'drift_detected': drift_result['drift_detected'],
            'performance_degraded': performance_degraded,
            'drift_info': drift_result,
            'performance_metrics': self.performance_monitor.get_metrics(),
            'retraining_stats': self.retraining_scheduler.get_statistics()
        }
    
    def get_full_status(self) -> Dict:
        """Get complete status of drift detection system"""
        return {
            'drift_statistics': self.drift_detector.get_drift_statistics(),
            'performance_metrics': self.performance_monitor.get_metrics(),
            'retraining_statistics': self.retraining_scheduler.get_statistics()
        }

