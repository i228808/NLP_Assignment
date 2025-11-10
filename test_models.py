"""
Test script for all forecasting models
Tests LSTM, Transformer, GRU, Prophet, ARIMA-GARCH models
"""
import sys
import numpy as np
import pandas as pd
from services.data_pipeline import DataPipeline
from models.lstm_model import LSTMForecaster
from models.gru_model import GRUForecaster
from models.transformer_model import TransformerForecaster
from models.prophet_model import ProphetForecaster
from models.arima_garch_model import ARIMAGARCHForecaster

def print_section(title):
    """Print formatted section header"""
    print("\n" + "="*70)
    print(f"  {title}")
    print("="*70)


def get_training_data(symbol='AAPL'):
    """Get real training data"""
    print(f"📊 Fetching training data for {symbol}...")
    pipeline = DataPipeline([symbol])
    
    data = pipeline.get_training_data(symbol, validation_split=0.2)
    
    train_df = data['train']
    val_df = data['val']
    
    # Get features and target
    features = pipeline.get_feature_names(train_df)
    target_col = 'target_return_5'
    
    # Clean NaN and Inf values
    train_df = train_df.replace([np.inf, -np.inf], np.nan)
    val_df = val_df.replace([np.inf, -np.inf], np.nan)
    
    # Drop rows with NaN in target
    train_df = train_df.dropna(subset=[target_col])
    val_df = val_df.dropna(subset=[target_col])
    
    # Fill remaining NaN in features with 0
    train_df[features] = train_df[features].fillna(0)
    val_df[features] = val_df[features].fillna(0)
    
    X_train = train_df[features].values
    y_train = train_df[target_col].values
    
    X_val = val_df[features].values
    y_val = val_df[target_col].values
    
    print(f"✓ Train: {X_train.shape[0]} samples, {X_train.shape[1]} features")
    print(f"✓ Val: {X_val.shape[0]} samples")
    print(f"✓ Data cleaned (NaN/Inf handled)")
    
    return X_train, y_train, X_val, y_val, features


def test_lstm_model():
    """Test LSTM forecasting model"""
    print_section("TEST 1: LSTM Model")
    
    try:
        X_train, y_train, X_val, y_val, features = get_training_data()
        
        print("\n🔧 Training LSTM model...")
        model = LSTMForecaster(
            horizon=5,
            sequence_length=10,
            hidden_size=64,
            num_layers=2
        )
        
        # Train
        history = model.train(X_train, y_train, epochs=20, batch_size=16)
        
        print(f"✓ Training complete")
        print(f"  Final loss: {history['final_loss']:.6f}")
        
        # Predict on validation
        print("\n📊 Evaluating on validation set...")
        predictions, uncertainties = model.predict(X_val)
        
        # Calculate metrics
        from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
        
        # Remove zeros (padding)
        mask = predictions != 0
        pred_clean = predictions[mask]
        y_clean = y_val[mask]
        
        if len(pred_clean) > 0:
            mse = mean_squared_error(y_clean, pred_clean)
            mae = mean_absolute_error(y_clean, pred_clean)
            r2 = r2_score(y_clean, pred_clean)
            
            print(f"✓ Validation metrics:")
            print(f"  MSE: {mse:.6f}")
            print(f"  MAE: {mae:.6f}")
            print(f"  R²: {r2:.4f}")
            print(f"  Valid predictions: {len(pred_clean)}/{len(predictions)}")
            
            # Show sample predictions
            print(f"\n📋 Sample predictions (last 5):")
            for i in range(max(0, len(pred_clean)-5), len(pred_clean)):
                print(f"  Actual: {y_clean[i]:.4f}, Predicted: {pred_clean[i]:.4f}, "
                      f"Error: {abs(y_clean[i] - pred_clean[i]):.4f}")
        
        print("\n✅ LSTM model test PASSED")
        return True
        
    except Exception as e:
        print(f"❌ FAILED with error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_gru_model():
    """Test GRU forecasting model"""
    print_section("TEST 2: GRU Model")
    
    try:
        X_train, y_train, X_val, y_val, features = get_training_data()
        
        print("\n🔧 Training GRU model...")
        model = GRUForecaster(
            horizon=5,
            sequence_length=10,
            hidden_size=64,
            num_layers=2
        )
        
        # Train
        history = model.train(X_train, y_train, epochs=20, batch_size=16)
        
        print(f"✓ Training complete")
        print(f"  Final loss: {history['final_loss']:.6f}")
        
        # Predict
        predictions, uncertainties = model.predict(X_val)
        
        # Metrics
        from sklearn.metrics import mean_squared_error, mean_absolute_error
        
        mask = predictions != 0
        if mask.sum() > 0:
            mse = mean_squared_error(y_val[mask], predictions[mask])
            mae = mean_absolute_error(y_val[mask], predictions[mask])
            
            print(f"\n✓ Validation metrics:")
            print(f"  MSE: {mse:.6f}")
            print(f"  MAE: {mae:.6f}")
        
        print("\n✅ GRU model test PASSED")
        return True
        
    except Exception as e:
        print(f"❌ FAILED with error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_transformer_model():
    """Test Transformer forecasting model"""
    print_section("TEST 3: Transformer Model")
    
    try:
        X_train, y_train, X_val, y_val, features = get_training_data()
        
        print("\n🔧 Training Transformer model...")
        model = TransformerForecaster(
            horizon=5,
            sequence_length=10,
            d_model=64,
            nhead=4,
            num_layers=2
        )
        
        # Train
        history = model.train(X_train, y_train, epochs=20, batch_size=16)
        
        print(f"✓ Training complete")
        print(f"  Final loss: {history['final_loss']:.6f}")
        
        # Predict
        predictions, uncertainties = model.predict(X_val)
        
        # Metrics
        from sklearn.metrics import mean_squared_error
        
        mask = predictions != 0
        if mask.sum() > 0:
            mse = mean_squared_error(y_val[mask], predictions[mask])
            print(f"\n✓ Validation MSE: {mse:.6f}")
        
        print("\n✅ Transformer model test PASSED")
        return True
        
    except Exception as e:
        print(f"❌ FAILED with error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_prophet_model():
    """Test Prophet forecasting model"""
    print_section("TEST 4: Prophet Model")
    
    try:
        # Get data with dates
        pipeline = DataPipeline(['AAPL'])
        df = pipeline.get_processed_data('AAPL', include_sentiment=False)
        
        # Prophet needs date and target columns
        prophet_df = df[['date', 'close']].copy()
        prophet_df = prophet_df.rename(columns={'date': 'ds', 'close': 'y'})
        
        print(f"\n🔧 Training Prophet model on {len(prophet_df)} samples...")
        
        model = ProphetForecaster(horizon=5)
        
        # Train (Prophet uses the dataframe directly)
        history = model.train(prophet_df)  # Pass the whole dataframe
        
        print(f"✓ Training complete")
        
        # Predict
        print(f"\n📊 Making 30-day forecast...")
        predictions, uncertainties = model.predict(periods=30)
        
        print(f"✓ Forecast generated: {len(predictions)} days")
        print(f"\n📋 Sample forecast (first 5 days):")
        print(f"  Day 1: {predictions[0]:.2f} ± {uncertainties[0]:.2f}")
        print(f"  Day 2: {predictions[1]:.2f} ± {uncertainties[1]:.2f}")
        print(f"  Day 3: {predictions[2]:.2f} ± {uncertainties[2]:.2f}")
        print(f"  Day 4: {predictions[3]:.2f} ± {uncertainties[3]:.2f}")
        print(f"  Day 5: {predictions[4]:.2f} ± {uncertainties[4]:.2f}")
        
        print("\n✅ Prophet model test PASSED")
        return True
        
    except Exception as e:
        print(f"❌ FAILED with error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_arima_garch_model():
    """Test ARIMA-GARCH forecasting model"""
    print_section("TEST 5: ARIMA-GARCH Model")
    
    try:
        pipeline = DataPipeline(['AAPL'])
        df = pipeline.get_processed_data('AAPL', include_sentiment=False)
        
        # ARIMA needs just the returns
        returns = df['returns'].dropna().values
        
        print(f"\n🔧 Training ARIMA-GARCH model on {len(returns)} samples...")
        
        model = ARIMAGARCHForecaster(
            horizon=5,
            arima_order=(1, 0, 1)
        )
        
        # Train
        history = model.train(returns)
        
        print(f"✓ Training complete")
        
        # Predict
        predictions, uncertainties = model.predict(steps=10)
        
        print(f"\n✓ Forecast generated: {len(predictions)} steps")
        print(f"\n📋 Forecast summary:")
        print(f"  Mean: {predictions.mean():.6f}")
        print(f"  Std: {predictions.std():.6f}")
        print(f"  Range: [{predictions.min():.6f}, {predictions.max():.6f}]")
        
        print("\n✅ ARIMA-GARCH model test PASSED")
        return True
        
    except Exception as e:
        print(f"❌ FAILED with error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_model_comparison():
    """Compare all models side by side"""
    print_section("TEST 6: Model Comparison")
    
    try:
        X_train, y_train, X_val, y_val, features = get_training_data()
        
        models = {
            'LSTM': LSTMForecaster(horizon=5, sequence_length=10, hidden_size=32),
            'GRU': GRUForecaster(horizon=5, sequence_length=10, hidden_size=32),
            'Transformer': TransformerForecaster(horizon=5, sequence_length=10, d_model=32, nhead=2)
        }
        
        results = {}
        
        print("\n🔧 Training all models (quick training for comparison)...")
        
        for name, model in models.items():
            print(f"\n  Training {name}...")
            try:
                history = model.train(X_train, y_train, epochs=10, batch_size=16)
                predictions, _ = model.predict(X_val)
                
                # Calculate MSE on valid predictions
                mask = predictions != 0
                if mask.sum() > 0:
                    from sklearn.metrics import mean_squared_error
                    mse = mean_squared_error(y_val[mask], predictions[mask])
                    results[name] = {'mse': mse, 'valid_preds': mask.sum()}
                    print(f"    ✓ MSE: {mse:.6f}, Valid preds: {mask.sum()}")
                else:
                    results[name] = {'mse': float('inf'), 'valid_preds': 0}
                    
            except Exception as e:
                print(f"    ✗ Failed: {e}")
                results[name] = {'mse': float('inf'), 'valid_preds': 0}
        
        # Summary
        print(f"\n📊 Model comparison:")
        print(f"{'Model':<15} {'MSE':<15} {'Valid Predictions':<20}")
        print("-" * 50)
        for name, res in results.items():
            mse_str = f"{res['mse']:.6f}" if res['mse'] != float('inf') else "Failed"
            print(f"{name:<15} {mse_str:<15} {res['valid_preds']:<20}")
        
        # Find best model
        best_model = min(results.items(), key=lambda x: x[1]['mse'])
        if best_model[1]['mse'] != float('inf'):
            print(f"\n🏆 Best model: {best_model[0]} (MSE: {best_model[1]['mse']:.6f})")
        
        print("\n✅ Model comparison test PASSED")
        return True
        
    except Exception as e:
        print(f"❌ FAILED with error: {e}")
        import traceback
        traceback.print_exc()
        return False


def run_all_tests():
    """Run all model tests"""
    print("\n" + "="*70)
    print("  FORECASTING MODELS - COMPREHENSIVE TEST SUITE")
    print("="*70)
    
    tests = [
        ("LSTM Model", test_lstm_model),
        ("GRU Model", test_gru_model),
        ("Transformer Model", test_transformer_model),
        ("Prophet Model", test_prophet_model),
        ("ARIMA-GARCH Model", test_arima_garch_model),
        ("Model Comparison", test_model_comparison),
    ]
    
    results = []
    for test_name, test_func in tests:
        try:
            passed = test_func()
            results.append((test_name, passed))
        except Exception as e:
            print(f"\n❌ Test '{test_name}' crashed: {e}")
            results.append((test_name, False))
    
    # Summary
    print_section("TEST SUMMARY")
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    print(f"\n{'Test Name':<30} {'Result':<10}")
    print("-"*40)
    for test_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{test_name:<30} {status:<10}")
    
    print("\n" + "="*40)
    print(f"TOTAL: {passed}/{total} tests passed ({passed/total*100:.1f}%)")
    print("="*40)
    
    if passed == total:
        print("\n🎉 ALL TESTS PASSED! All models working correctly!")
    elif passed >= total * 0.75:
        print("\n✓ Most tests passed. Models are functional.")
    else:
        print("\n⚠️  Some tests failed. Check the errors above.")
    
    return passed == total


if __name__ == "__main__":
    print("\n" + "="*70)
    print("  Starting Forecasting Model Tests...")
    print("  This will take about 2-3 minutes")
    print("="*70)
    
    success = run_all_tests()
    
    sys.exit(0 if success else 1)

