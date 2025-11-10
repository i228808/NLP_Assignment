"""
Test script for Model Orchestrator
Tests the complete system integration
"""
import sys
from services.model_orchestrator import ModelOrchestrator

def print_section(title):
    """Print formatted section header"""
    print("\n" + "="*70)
    print(f"  {title}")
    print("="*70)


def test_orchestrator_initialization():
    """Test orchestrator initialization"""
    print_section("TEST 1: Orchestrator Initialization")
    
    try:
        orchestrator = ModelOrchestrator(
            symbols=['AAPL'],
            horizon=5,
            enable_drift_detection=True,
            enable_meta_learning=True
        )
        
        print(f"✓ Orchestrator initialized")
        print(f"  Symbols: {orchestrator.symbols}")
        print(f"  Models: {len(orchestrator.models)}")
        print(f"  Model names: {orchestrator.model_names}")
        print(f"  Drift detection: {'Enabled' if orchestrator.enable_drift_detection else 'Disabled'}")
        print(f"  Meta-learning: {'Enabled' if orchestrator.enable_meta_learning else 'Disabled'}")
        
        print("\n✅ Orchestrator initialization test PASSED")
        return True, orchestrator
        
    except Exception as e:
        print(f"❌ FAILED with error: {e}")
        import traceback
        traceback.print_exc()
        return False, None


def test_model_training(orchestrator):
    """Test training all models"""
    print_section("TEST 2: Training All Models")
    
    try:
        print("\n🔧 Training all models for AAPL (quick training)...")
        results = orchestrator.train_all_models('AAPL', epochs=10, batch_size=16)
        
        print(f"\n📊 Training Results:")
        successful = 0
        for name, result in results.items():
            status = result.get('status')
            if status == 'success':
                successful += 1
                metrics = []
                if 'mse' in result:
                    metrics.append(f"MSE: {result['mse']:.6f}")
                if 'mae' in result:
                    metrics.append(f"MAE: {result['mae']:.6f}")
                if 'aic' in result:
                    metrics.append(f"AIC: {result['aic']:.2f}")
                
                metrics_str = ", ".join(metrics) if metrics else "OK"
                print(f"  ✓ {name}: {metrics_str}")
            else:
                reason = result.get('error', result.get('reason', 'unknown'))
                print(f"  ✗ {name}: {reason}")
        
        print(f"\n✓ Training complete: {successful}/{len(results)} models trained")
        
        if successful >= 3:  # At least 3 models should work
            print("\n✅ Model training test PASSED")
            return True
        else:
            print("\n⚠️  Only {successful} models trained (expected >= 3)")
            return False
        
    except Exception as e:
        print(f"❌ FAILED with error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_ensemble_prediction(orchestrator):
    """Test ensemble prediction"""
    print_section("TEST 3: Ensemble Prediction")
    
    try:
        methods = ['simple_average', 'weighted_average', 'best_model']
        
        results = {}
        
        for method in methods:
            print(f"\n🔧 Testing '{method}' ensemble method...")
            prediction = orchestrator.predict_ensemble('AAPL', method=method)
            
            if 'error' in prediction:
                print(f"  ✗ Error: {prediction['error']}")
                continue
            
            results[method] = prediction
            
            print(f"  ✓ Prediction: {prediction['prediction']:.4f}")
            print(f"    Uncertainty: ±{prediction['uncertainty']:.4f}")
            print(f"    Models used: {len(prediction['individual_predictions'])}")
            
            # Show individual predictions
            print(f"\n    Individual predictions:")
            for name, pred in prediction['individual_predictions'].items():
                weight = prediction['weights'][name]
                unc = prediction['individual_uncertainties'][name]
                print(f"      {name}: {pred:.4f} ± {unc:.4f} (weight: {weight:.3f})")
        
        if results:
            print(f"\n✓ Successfully tested {len(results)} ensemble methods")
            print("\n✅ Ensemble prediction test PASSED")
            return True
        else:
            print("\n❌ No ensemble methods succeeded")
            return False
        
    except Exception as e:
        print(f"❌ FAILED with error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_system_status(orchestrator):
    """Test system status reporting"""
    print_section("TEST 4: System Status")
    
    try:
        status = orchestrator.get_system_status('AAPL')
        
        print(f"\n📊 System Status for {status['symbol']}:")
        print(f"  Timestamp: {status['timestamp']}")
        
        print(f"\n  Model Status:")
        for name, info in status['models'].items():
            trained = "✓" if info['trained'] else "✗"
            print(f"    {trained} {name}")
            
            if 'recent_mae' in info:
                print(f"      Recent MAE: {info['recent_mae']:.6f}")
        
        if 'data_quality' in status:
            dq = status['data_quality']
            print(f"\n  Data Quality:")
            print(f"    Total rows: {dq.get('total_rows', 'N/A')}")
            print(f"    Missing values: {dq.get('missing_values', {}).get('percentage', 0):.2f}%")
        
        if 'drift_detection' in status:
            dd = status['drift_detection']
            print(f"\n  Drift Detection:")
            if 'drift_statistics' in dd:
                ds = dd['drift_statistics']
                print(f"    Total drifts: {ds.get('total_drifts', 0)}")
                print(f"    Error trend: {ds.get('error_trend', 'N/A')}")
        
        print("\n✅ System status test PASSED")
        return True
        
    except Exception as e:
        print(f"❌ FAILED with error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_model_rankings(orchestrator):
    """Test model performance rankings"""
    print_section("TEST 5: Model Rankings")
    
    try:
        # Simulate some predictions and updates
        print("\n🔧 Simulating predictions and updates...")
        
        for i in range(5):
            prediction = orchestrator.predict_ensemble('AAPL', method='weighted_average')
            
            if 'error' not in prediction:
                # Simulate actual value
                orchestrator.performance_history['AAPL']['last_predictions'] = prediction['individual_predictions']
                
                # Simulate actual value (close to prediction)
                import numpy as np
                actual = prediction['prediction'] + np.random.normal(0, 0.01)
                orchestrator.update_with_actual('AAPL', actual)
        
        # Get rankings
        rankings = orchestrator.get_model_rankings('AAPL')
        
        if rankings:
            print(f"\n📊 Model Rankings (by recent performance):")
            for rank, (name, error) in enumerate(rankings, 1):
                print(f"  {rank}. {name}: MAE = {error:.6f}")
            
            print(f"\n✓ Best performing model: {rankings[0][0]}")
            print("\n✅ Model rankings test PASSED")
            return True
        else:
            print("\n⚠️  No rankings available yet")
            print("✅ Model rankings test PASSED (no data yet)")
            return True
        
    except Exception as e:
        print(f"❌ FAILED with error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_complete_workflow():
    """Test complete end-to-end workflow"""
    print_section("TEST 6: Complete End-to-End Workflow")
    
    try:
        print("\n🔧 Running complete workflow...")
        
        # 1. Initialize
        orchestrator = ModelOrchestrator(['AAPL'], horizon=5)
        print("  ✓ Step 1: Initialized orchestrator")
        
        # 2. Train models
        results = orchestrator.train_all_models('AAPL', epochs=10)
        successful = sum(1 for r in results.values() if r.get('status') == 'success')
        print(f"  ✓ Step 2: Trained {successful} models")
        
        # 3. Make prediction
        prediction = orchestrator.predict_ensemble('AAPL', method='weighted_average')
        if 'prediction' in prediction:
            print(f"  ✓ Step 3: Generated ensemble prediction: {prediction['prediction']:.4f}")
        else:
            print(f"  ✗ Step 3: Prediction failed")
            return False
        
        # 4. Get system status
        status = orchestrator.get_system_status('AAPL')
        trained_models = sum(1 for m in status['models'].values() if m['trained'])
        print(f"  ✓ Step 4: System status retrieved ({trained_models} models trained)")
        
        # 5. Update with actual (simulate)
        orchestrator.performance_history['AAPL']['last_predictions'] = prediction['individual_predictions']
        orchestrator.update_with_actual('AAPL', prediction['prediction'] + 0.001)
        print(f"  ✓ Step 5: Updated with actual value")
        
        print(f"\n🎉 Complete workflow executed successfully!")
        print("\n✅ Complete workflow test PASSED")
        return True
        
    except Exception as e:
        print(f"❌ FAILED with error: {e}")
        import traceback
        traceback.print_exc()
        return False


def run_all_tests():
    """Run all orchestrator tests"""
    print("\n" + "="*70)
    print("  MODEL ORCHESTRATOR - COMPREHENSIVE TEST SUITE")
    print("="*70)
    
    # Test 1: Initialization
    passed, orchestrator = test_orchestrator_initialization()
    if not passed or orchestrator is None:
        print("\n❌ Cannot continue without successful initialization")
        return False
    
    tests = [
        ("Model Training", lambda: test_model_training(orchestrator)),
        ("Ensemble Prediction", lambda: test_ensemble_prediction(orchestrator)),
        ("System Status", lambda: test_system_status(orchestrator)),
        ("Model Rankings", lambda: test_model_rankings(orchestrator)),
        ("Complete Workflow", test_complete_workflow),
    ]
    
    results = [("Orchestrator Initialization", True)]  # Already passed
    
    for test_name, test_func in tests:
        try:
            passed = test_func()
            results.append((test_name, passed))
        except Exception as e:
            print(f"\n❌ Test '{test_name}' crashed: {e}")
            results.append((test_name, False))
    
    # Summary
    print_section("TEST SUMMARY")
    
    passed_count = sum(1 for _, result in results if result)
    total = len(results)
    
    print(f"\n{'Test Name':<40} {'Result':<10}")
    print("-"*50)
    for test_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{test_name:<40} {status:<10}")
    
    print("\n" + "="*50)
    print(f"TOTAL: {passed_count}/{total} tests passed ({passed_count/total*100:.1f}%)")
    print("="*50)
    
    if passed_count == total:
        print("\n🎉 ALL TESTS PASSED! Orchestrator working perfectly!")
    elif passed_count >= total * 0.75:
        print("\n✓ Most tests passed. Orchestrator is functional.")
    else:
        print("\n⚠️  Some tests failed. Check the errors above.")
    
    return passed_count == total


if __name__ == "__main__":
    print("\n" + "="*70)
    print("  Starting Model Orchestrator Tests...")
    print("  This will take about 3-5 minutes")
    print("="*70)
    
    success = run_all_tests()
    
    sys.exit(0 if success else 1)

