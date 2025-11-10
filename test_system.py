"""
Quick test script to verify system functionality
"""
import numpy as np
from services.data_ingestion import DataIngestionService
from services.feature_engineering import FeatureEngineeringService
from services.drift_detection import ElasticDriftDetector
from models.lstm_model import LSTMForecaster
from models.prophet_model import ProphetForecaster


def test_data_ingestion():
    """Test data ingestion"""
    print("Testing Data Ingestion...")
    
    service = DataIngestionService(['AAPL'])
    df = service.fetch_market_data('AAPL')
    
    assert not df.empty, "Data should not be empty"
    assert 'close' in df.columns, "Should have close column"
    
    print(f"✓ Fetched {len(df)} rows for AAPL")
    print(f"  Columns: {list(df.columns)}")
    return df


def test_feature_engineering(df):
    """Test feature engineering"""
    print("\nTesting Feature Engineering...")
    
    service = FeatureEngineeringService()
    df_features = service.engineer_features(df, include_targets=False)
    
    assert not df_features.empty, "Features should not be empty"
    assert 'rsi' in df_features.columns, "Should have RSI"
    assert 'macd' in df_features.columns, "Should have MACD"
    
    print(f"✓ Created {len(df_features.columns)} features")
    print(f"  Sample features: {list(df_features.columns)[:10]}")
    return df_features


def test_drift_detection():
    """Test drift detection"""
    print("\nTesting Drift Detection...")
    
    detector = ElasticDriftDetector()
    
    # Simulate some errors
    for i in range(50):
        error = np.random.normal(0.01, 0.005)
        result = detector.update(error)
    
    # Simulate drift
    for i in range(10):
        error = np.random.normal(0.05, 0.01)  # Higher errors
        result = detector.update(error)
    
    stats = detector.get_drift_statistics()
    print(f"✓ Drift detector working")
    print(f"  Total drifts detected: {stats['total_drifts']}")


def test_model_training(df):
    """Test model training"""
    print("\nTesting Model Training...")
    
    service = FeatureEngineeringService()
    df_features = service.engineer_features(df, include_targets=True)
    
    # Prepare data
    feature_names = service.get_feature_names(df_features)
    X = df_features[feature_names].values[:100]  # Use first 100 samples
    y = df_features['close'].values[:100]
    
    # Test LSTM
    print("  Training LSTM (small dataset)...")
    lstm = LSTMForecaster(horizon=5, sequence_length=10)
    result = lstm.train(X, y, epochs=5, batch_size=16)
    print(f"  ✓ LSTM trained. Loss: {result.get('final_loss', 'N/A')}")
    
    # Make prediction
    pred, unc = lstm.predict(X[:50])
    print(f"  ✓ LSTM prediction shape: {pred.shape}")


def test_prophet():
    """Test Prophet model"""
    print("\nTesting Prophet Model...")
    
    # Create synthetic data
    dates = pd.date_range(start='2023-01-01', periods=100, freq='D')
    y = np.cumsum(np.random.randn(100)) + 100
    
    model = ProphetForecaster(horizon=10)
    
    import pandas as pd
    result = model.train(None, y, dates=dates)
    print(f"  ✓ Prophet trained. Status: {result.get('status', 'N/A')}")
    
    pred, unc = model.predict(periods=10)
    print(f"  ✓ Prophet prediction shape: {pred.shape}")


def main():
    """Run all tests"""
    print("=" * 60)
    print("TESTING ADAPTIVE FINTECH FORECASTING SYSTEM")
    print("=" * 60)
    
    try:
        # Test data ingestion
        df = test_data_ingestion()
        
        # Test feature engineering
        df_features = test_feature_engineering(df)
        
        # Test drift detection
        test_drift_detection()
        
        # Test model training
        test_model_training(df)
        
        # Test Prophet
        test_prophet()
        
        print("\n" + "=" * 60)
        print("✓ ALL TESTS PASSED!")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n✗ TEST FAILED: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    import pandas as pd
    main()

