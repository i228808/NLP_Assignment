# 🔄 Retraining Triggers - Complete Guide

## **What Causes Models to Retrain?**

The system has **5 different triggers** for retraining, working at multiple levels to ensure models stay accurate.

---

## **TRIGGER 1: Scheduled Updates ⏰**

**Code Location**: `services/adaptive_training.py` → `should_retrain()` method

Each model has a **different update schedule** based on its specialization:

```python
ModelSpecialization.SPECIALIZATIONS = {
    'LSTM': {
        'update_frequency': 'daily',    # ✅ Retrains every 1 day
        'horizon': 1,  # Short-term specialist
    },
    'Transformer': {
        'update_frequency': 'daily',    # ✅ Retrains every 1 day
        'horizon': 1,
    },
    'GRU': {
        'update_frequency': 'weekly',   # ✅ Retrains every 7 days
        'horizon': 5,  # Mid-term specialist
    },
    'Prophet': {
        'update_frequency': 'monthly',  # ✅ Retrains every 30 days
        'horizon': 20,  # Long-term specialist
    },
    'ARIMA': {
        'update_frequency': 'weekly',   # ✅ Retrains every 7 days
        'horizon': 10,
    }
}
```

### **Logic**:
```python
def should_retrain(self, model_name: str) -> bool:
    spec = ModelSpecialization.SPECIALIZATIONS[model_name]
    last_train = self.last_training[model_name]
    now = datetime.now()
    
    # Check schedule
    if spec['update_frequency'] == 'daily':
        should_update = (now - last_train).days >= 1
    elif spec['update_frequency'] == 'weekly':
        should_update = (now - last_train).days >= 7
    elif spec['update_frequency'] == 'monthly':
        should_update = (now - last_train).days >= 30
    
    return should_update
```

### **Why Different Schedules?**
- **Daily (LSTM/Transformer)**: Short-term models need frequent updates to catch recent patterns
- **Weekly (GRU/ARIMA)**: Mid-term models balance stability with adaptation
- **Monthly (Prophet)**: Long-term seasonality changes slowly

---

## **TRIGGER 2: Performance Degradation 📉**

**Code Location**: `services/adaptive_training.py` → `should_retrain()` method

Automatically triggers when model accuracy drops significantly.

### **Logic**:
```python
def should_retrain(self, model_name: str) -> bool:
    # ... schedule check ...
    
    # Check performance degradation
    recent_errors = list(self.performance_windows[model_name])
    
    if len(recent_errors) >= 10:
        recent_avg = np.mean(recent_errors[-5:])      # Last 5 predictions
        historical_avg = np.mean(recent_errors[:5])   # First 5 predictions
        
        # If recent performance is 20% worse, retrain!
        if recent_avg > historical_avg * 1.2:
            logger.warning(f"{model_name} performance degraded! Triggering retrain.")
            return True
    
    return should_update
```

### **Example**:
```
LSTM Performance Window (MAE):
[0.015, 0.014, 0.016, 0.015, 0.014] ← Historical: avg = 0.0148
[0.018, 0.020, 0.019, 0.021, 0.022] ← Recent: avg = 0.0200

Check: 0.0200 > 0.0148 * 1.2 (0.0178)
Result: ✅ YES! Trigger retraining
```

### **Why 20% threshold?**
- Too sensitive (5%): Triggers on normal noise
- Too loose (50%): Model degrades too much before retraining
- 20% is the sweet spot: Catches real degradation while avoiding false alarms

---

## **TRIGGER 3: Drift Detection 🌊**

**Code Location**: `services/drift_detection.py` → `ElasticDriftDetector`

Detects **concept drift** when market behavior fundamentally changes.

### **Algorithms Used**:
```python
self.detectors = {
    'adwin': drift.ADWIN(delta=0.001),          # Adaptive Windowing
    'page_hinkley': drift.PageHinkley(          # Cumulative difference
        threshold=10.0,
        min_instances=30,
        delta=0.005
    ),
    'kswin': drift.KSWIN(                       # Kolmogorov-Smirnov test
        alpha=0.005,
        window_size=100,
        stat_size=30
    )
}
```

### **Drift Trigger Logic**:
```python
def check_drift(self, error):
    votes = []
    
    # Each detector votes
    for name, detector in self.detectors.items():
        detector.update(error)
        if detector.drift_detected:
            votes.append(name)
    
    # Trigger if 1+ detectors agree (tuned to be sensitive)
    return len(votes) >= self.min_detectors_agree  # min_detectors_agree = 1
```

### **When Drift Occurs**:
```
Example: Market transitions from Bull Market → Bear Market

Day 1-50 (Bull Market):
  Errors: [0.010, 0.012, 0.011, 0.010, ...]
  Distribution: Mean = 0.011, Std = 0.001
  
Day 51-60 (Bear Market Starts):
  Errors: [0.025, 0.030, 0.028, 0.032, ...]
  Distribution: Mean = 0.029, Std = 0.003
  
KSWIN Detector:
  ✅ Detects distribution shift!
  
ADWIN Detector:
  ✅ Detects mean change!
  
Result: 2/3 detectors triggered → DRIFT DETECTED!
Action: Trigger full retraining of all models
```

### **Integration with Main System**:
```python
# In model_orchestrator.py
def update_with_actual(self, symbol: str, actual_value: float):
    # Calculate errors
    for model_name, prediction in last_predictions.items():
        error = abs(prediction - actual_value)
        self.performance_history[symbol][model_name].append(error)
    
    # Update drift detector
    if self.enable_drift_detection:
        avg_error = np.mean([abs(p - actual_value) for p in last_predictions.values()])
        result = self.drift_detectors[symbol].update(avg_error)
        
        if result['should_retrain']:  # ✅ DRIFT DETECTED!
            logger.warning(f"Drift detected for {symbol}! Retraining recommended.")
            # Trigger retraining...
```

---

## **TRIGGER 4: Manual Trigger (Force) 🔧**

**Code Location**: `services/adaptive_training.py` → `should_retrain(force=True)`

User or system can manually force retraining.

### **Usage**:
```python
# In dashboard or API
if st.button("🔧 Force Retrain"):
    engine.train_specialized_model('LSTM', 'AAPL', force=True)

# In code
if engine.should_retrain('LSTM', force=True):
    # Always returns True when force=True
    retrain_model()
```

### **When to Use**:
- Major news event (e.g., Fed rate change)
- Model showing strange predictions
- Testing/debugging
- After system maintenance

---

## **TRIGGER 5: Online Updates (Continuous Fine-Tuning) 🔄**

**Code Location**: `services/adaptive_training.py` → `online_update()`

**Not full retraining**, but incremental updates happen continuously!

### **Logic**:
```python
def online_update(self, model_name: str, symbol: str, new_data: pd.DataFrame):
    """Incrementally update model with new data"""
    
    # Add to experience buffer
    for _, row in new_data.iterrows():
        self.experience_buffers[symbol].append(row.to_dict())
    
    # For deep learning models: fine-tune on recent data
    recent_data = list(self.experience_buffers[symbol])[-100:]
    
    if len(recent_data) >= 50:
        # Fine-tune with LOW learning rate (incremental update)
        model.train(
            X_new, y_new,
            epochs=5,              # Few epochs for quick update
            batch_size=16,
            learning_rate=0.00001  # VERY low LR for stability
        )
```

### **Trigger Frequency**:
```python
# In dashboard or automated loop
while True:
    new_data = fetch_latest_market_data()  # Get today's data
    
    # Trigger online update for each model
    engine.online_update('LSTM', 'AAPL', new_data)      # ✅ Every day
    engine.online_update('Transformer', 'AAPL', new_data)  # ✅ Every day
    engine.online_update('GRU', 'AAPL', new_data)       # ✅ Every day
    
    sleep(86400)  # Wait 24 hours
```

### **Difference from Full Retraining**:
| Aspect | Online Update | Full Retraining |
|--------|--------------|-----------------|
| **Data** | Last 50-100 samples | Full historical dataset |
| **Epochs** | 5 epochs | 100-120 epochs |
| **Learning Rate** | 0.00001 (very low) | 0.0001 (normal) |
| **Time** | ~10 seconds | ~5-10 minutes |
| **Purpose** | Quick adaptation | Complete refresh |

---

## **🔄 COMPLETE RETRAINING WORKFLOW**

### **Day-to-Day Operation**:

```
09:00 - Market Opens
  ├─ Fetch new data
  ├─ Online update LSTM (10 sec) ← TRIGGER 5
  ├─ Online update Transformer (10 sec) ← TRIGGER 5
  └─ Make predictions

16:00 - Market Closes
  ├─ Get actual prices
  ├─ Calculate errors
  ├─ Update drift detector
  └─ Update performance windows

16:30 - Scheduled Check
  ├─ Check LSTM schedule (daily) ← TRIGGER 1
  │   └─ Last trained: Yesterday → ✅ RETRAIN!
  ├─ Check GRU schedule (weekly) ← TRIGGER 1
  │   └─ Last trained: 3 days ago → ⏭️ Skip
  └─ Check Prophet schedule (monthly) ← TRIGGER 1
      └─ Last trained: 10 days ago → ⏭️ Skip

17:00 - Performance Check
  ├─ LSTM recent MAE: 0.025 ← TRIGGER 2
  ├─ LSTM historical MAE: 0.015
  ├─ Check: 0.025 > 0.015 * 1.2 (0.018)
  └─ ✅ YES! Trigger additional retraining

17:30 - Drift Check
  ├─ Average error increased from 0.015 → 0.030
  ├─ ADWIN: ✅ DRIFT DETECTED! ← TRIGGER 3
  ├─ Page-Hinkley: ⏭️ No drift
  ├─ KSWIN: ✅ DRIFT DETECTED! ← TRIGGER 3
  ├─ 2/3 detectors triggered
  └─ ✅ RETRAIN ALL MODELS!
```

### **Weekly Operation**:
```
Sunday 00:00 - Weekly Maintenance
  ├─ Check GRU schedule (weekly) ← TRIGGER 1
  │   └─ Last trained: 7 days ago → ✅ RETRAIN!
  └─ Check ARIMA schedule (weekly) ← TRIGGER 1
      └─ Last trained: 7 days ago → ✅ RETRAIN!
```

### **Monthly Operation**:
```
1st of Month 00:00 - Monthly Maintenance
  └─ Check Prophet schedule (monthly) ← TRIGGER 1
      └─ Last trained: 30 days ago → ✅ RETRAIN!
```

---

## **📊 VISUALIZATION: Trigger Hierarchy**

```
┌─────────────────────────────────────────────────────────┐
│                   RETRAINING SYSTEM                      │
└─────────────────────────────────────────────────────────┘
                          │
        ┌─────────────────┼─────────────────┐
        │                 │                 │
    CONTINUOUS        SCHEDULED         ON-DEMAND
   (Every Day)     (Time-Based)       (Event-Based)
        │                 │                 │
        │                 │                 │
   ┌────▼────┐      ┌─────▼─────┐    ┌─────▼──────┐
   │ Online  │      │  Daily:   │    │Performance │
   │ Updates │      │  LSTM,    │    │Degradation │
   │         │      │  Trans.   │    │  (>20%)    │
   │5 epochs │      │           │    │            │
   │0.00001  │      │  Weekly:  │    │            │
   │  LR     │      │  GRU,     │    │            │
   └─────────┘      │  ARIMA    │    └────────────┘
                    │           │
                    │  Monthly: │    ┌────────────┐
                    │  Prophet  │    │   Drift    │
                    └───────────┘    │ Detection  │
                                     │ (ADWIN,    │
                                     │  KSWIN)    │
                                     └────────────┘
                                     
                                     ┌────────────┐
                                     │  Manual    │
                                     │  Trigger   │
                                     │ (Force)    │
                                     └────────────┘
```

---

## **🎯 HOW TO MONITOR TRIGGERS IN DASHBOARD**

### **In the Adaptive UI** (`dashboard/adaptive_ui.py`):

1. **Scheduled Triggers** - "Pending Retraining" metric shows models due for update
2. **Performance Triggers** - Performance timeline shows degradation
3. **Drift Triggers** - System monitor shows drift detection status
4. **Online Updates** - Update log shows continuous learning activity
5. **Manual Triggers** - Train button forces immediate retraining

### **In Code**:
```python
# Check if model needs retraining
if engine.should_retrain('LSTM'):
    print("🔔 LSTM needs retraining!")
    
    # See why
    last_train = engine.last_training['LSTM']
    days_since = (datetime.now() - last_train).days
    print(f"📅 Days since last train: {days_since}")
    
    # Check performance
    recent_errors = list(engine.performance_windows['LSTM'])
    if recent_errors:
        recent_mae = np.mean(recent_errors[-5:])
        print(f"📊 Recent MAE: {recent_mae:.6f}")
```

---

## **💡 KEY INSIGHTS**

### **Multi-Level Protection**:
1. **Fast adaptation**: Online updates (every day)
2. **Regular updates**: Scheduled retraining (daily/weekly/monthly)
3. **Emergency response**: Performance degradation (when needed)
4. **Structural changes**: Drift detection (major shifts)
5. **Manual control**: Force trigger (user control)

### **Why This Design?**
- ✅ **Never stale**: Models always have recent data
- ✅ **Efficient**: Online updates avoid expensive retraining
- ✅ **Responsive**: Performance triggers catch problems early
- ✅ **Robust**: Drift detection handles market regime changes
- ✅ **Flexible**: Manual triggers for special cases

### **Resource Management**:
```
Daily:
  - Online updates (LSTM, Transformer, GRU): ~30 seconds total
  - Scheduled retraining (LSTM, Transformer): ~10 minutes total
  
Weekly:
  - Scheduled retraining (GRU, ARIMA): ~15 minutes total
  
Monthly:
  - Scheduled retraining (Prophet): ~5 minutes
  
As-Needed:
  - Drift-triggered: Full retraining all models (~30 minutes)
```

---

## **🚀 SUMMARY**

| Trigger | Frequency | What | Why | Time |
|---------|-----------|------|-----|------|
| **Online Updates** | Daily | Fine-tune | Quick adaptation | ~10s |
| **Scheduled (Daily)** | Daily | Full retrain | Fresh short-term patterns | ~5min |
| **Scheduled (Weekly)** | Weekly | Full retrain | Mid-term stability | ~10min |
| **Scheduled (Monthly)** | Monthly | Full retrain | Long-term seasonality | ~5min |
| **Performance** | As needed | Full retrain | Fix degradation | ~5-10min |
| **Drift Detection** | As needed | Full retrain | Market regime shift | ~30min |
| **Manual** | On demand | Full retrain | User control | ~5-10min |

**Result**: Models are ALWAYS learning and never become stale! 🎉

