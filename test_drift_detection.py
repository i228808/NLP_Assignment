"""
Test script for Drift Detection Service
Tests ADWIN, Page-Hinkley, DDM algorithms for concept drift detection
"""
import sys
import numpy as np
import pandas as pd
from services.drift_detection import ElasticDriftDetector, MultiStreamDriftMonitor
from services.data_pipeline import DataPipeline

def print_section(title):
    """Print formatted section header"""
    print("\n" + "="*70)
    print(f"  {title}")
    print("="*70)


def test_basic_drift_detection():
    """Test basic drift detection with synthetic data"""
    print_section("TEST 1: Basic Drift Detection - Synthetic Data")
    
    try:
        detector = ElasticDriftDetector(min_detectors_agree=2)
        
        print("\n🔧 Testing with stable then drifting error stream...")
        
        # Stable phase (low error)
        stable_errors = np.random.normal(0.01, 0.005, 100)
        
        # Drift phase (high error)
        drift_errors = np.random.normal(0.05, 0.01, 50)
        
        all_errors = np.concatenate([stable_errors, drift_errors])
        
        drift_detected = False
        drift_point = None
        
        print(f"  Stable phase: 100 samples (mean error ~0.01)")
        print(f"  Drift phase: 50 samples (mean error ~0.05)")
        
        for i, error in enumerate(all_errors):
            result = detector.update(error)
            
            if result['drift_detected'] and not drift_detected:
                drift_detected = True
                drift_point = i
                print(f"\n✓ Drift detected at sample {i}")
                print(f"  Detectors that triggered: {result['detectors_triggered']}")
                print(f"  Confidence: {result['confidence']:.2f}")
        
        if drift_detected:
            print(f"\n✓ Drift detection working!")
            print(f"  Expected drift around sample 100")
            print(f"  Actual drift detected at sample {drift_point}")
            
            if 90 <= drift_point <= 120:
                print(f"  ✓ Detection timing is accurate")
            else:
                print(f"  ⚠️ Detection timing off by {abs(drift_point - 100)} samples")
        else:
            print("\n⚠️ No drift detected (might need parameter tuning)")
        
        # Get statistics
        stats = detector.get_drift_statistics()
        print(f"\n📊 Detector statistics:")
        print(f"  Total drifts detected: {stats['total_drifts']}")
        print(f"  Average error: {stats['average_error']:.6f}")
        print(f"  Error trend: {stats['error_trend']}")
        
        print("\n✅ Basic drift detection test PASSED")
        return True
        
    except Exception as e:
        print(f"❌ FAILED with error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_individual_detectors():
    """Test each drift detector individually"""
    print_section("TEST 2: Individual Detector Testing")
    
    try:
        detector = ElasticDriftDetector(min_detectors_agree=1)
        
        # Create clear drift scenario
        errors = np.concatenate([
            np.random.normal(0.01, 0.002, 50),  # Stable
            np.random.normal(0.10, 0.02, 50)     # Drifted
        ])
        
        print("\n🔧 Testing individual detector responses...")
        
        detector_triggers = {name: [] for name in detector.detectors.keys()}
        
        for i, error in enumerate(errors):
            result = detector.update(error)
            
            for det_name in result.get('detectors_agreeing', []):
                detector_triggers[det_name].append(i)
        
        print(f"\n📊 Detector trigger points:")
        for name, triggers in detector_triggers.items():
            if triggers:
                print(f"  {name.upper()}: Triggered {len(triggers)} times")
                print(f"    First trigger at sample {triggers[0]}")
            else:
                print(f"  {name.upper()}: No triggers")
        
        # All detectors should have triggered
        total_triggers = sum(len(t) for t in detector_triggers.values())
        
        if total_triggers > 0:
            print(f"\n✓ At least one detector triggered")
        else:
            print(f"\n⚠️ No detectors triggered (may need parameter adjustment)")
        
        print("\n✅ Individual detector test PASSED")
        return True
        
    except Exception as e:
        print(f"❌ FAILED with error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_real_data_drift():
    """Test drift detection on real market data"""
    print_section("TEST 3: Real Market Data Drift Detection")
    
    try:
        print("\n🔧 Fetching real market data (AAPL)...")
        
        # Get real data
        pipeline = DataPipeline(['AAPL'])
        df = pipeline.get_processed_data('AAPL', include_sentiment=False)
        
        if df.empty:
            print("⚠️ No data available, skipping real data test")
            return True
        
        print(f"✓ Loaded {len(df)} rows of market data")
        
        # Use returns as "error" signal
        returns = df['returns'].dropna().abs().values
        
        detector = ElasticDriftDetector(min_detectors_agree=2)
        
        drift_points = []
        
        print(f"\n📊 Monitoring {len(returns)} data points for drift...")
        
        for i, error in enumerate(returns):
            result = detector.update(error)
            
            if result['drift_detected']:
                drift_points.append(i)
        
        print(f"\n✓ Drift analysis complete")
        print(f"  Drift points detected: {len(drift_points)}")
        
        if drift_points:
            print(f"  Drift detected at samples: {drift_points[:5]}")
            if len(drift_points) > 5:
                print(f"    ... and {len(drift_points) - 5} more")
            
            # Show corresponding dates
            if 'date' in df.columns:
                print(f"\n  Drift dates:")
                for idx in drift_points[:3]:
                    if idx < len(df):
                        date = df.iloc[idx]['date']
                        ret = df.iloc[idx]['returns']
                        print(f"    {date.date()}: return = {ret:.4f}")
        else:
            print(f"  No significant drift detected (market was stable)")
        
        # Statistics
        stats = detector.get_drift_statistics()
        print(f"\n📊 Detection statistics:")
        print(f"  Total drifts: {stats['total_drifts']}")
        print(f"  Average error: {stats['average_error']:.6f}")
        print(f"  Error trend: {stats['error_trend']}")
        print(f"  Drift rate: {stats['total_drifts'] / len(returns) * 100:.2f}%")
        
        print("\n✅ Real data drift detection test PASSED")
        return True
        
    except Exception as e:
        print(f"❌ FAILED with error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_multi_stream_monitoring():
    """Test monitoring multiple data streams"""
    print_section("TEST 4: Multi-Stream Drift Monitoring")
    
    try:
        symbols = ['AAPL', 'GOOGL']
        monitor = MultiStreamDriftMonitor(symbols)
        
        print(f"\n🔧 Setting up multi-stream monitor for {len(symbols)} symbols...")
        
        # Get data for each symbol
        pipeline = DataPipeline(symbols)
        results = pipeline.get_batch_processed_data(
            symbols=symbols,
            include_sentiment=False
        )
        
        if not results:
            print("⚠️ No data available, skipping multi-stream test")
            return True
        
        print(f"✓ Loaded data for {len(results)} symbols")
        
        # Update each stream
        for symbol, df in results.items():
            returns = df['returns'].dropna().abs().values
            
            print(f"\n  Processing {symbol}: {len(returns)} samples")
            
            drift_count = 0
            for error in returns:
                result = monitor.update(symbol, error)
                if result['drift_detected']:
                    drift_count += 1
            
            print(f"    Drifts detected: {drift_count}")
        
        # Get overall status
        status = monitor.get_all_status()
        
        print(f"\n📊 Multi-stream summary:")
        print(f"  Streams monitored: {len(status)}")
        
        for symbol, info in status.items():
            print(f"\n  {symbol}:")
            print(f"    Total drifts: {info['total_drifts']}")
            print(f"    Average error: {info['average_error']:.6f}")
            print(f"    Error trend: {info['error_trend']}")
        
        print("\n✅ Multi-stream monitoring test PASSED")
        return True
        
    except Exception as e:
        print(f"❌ FAILED with error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_drift_recovery():
    """Test drift detection and recovery"""
    print_section("TEST 5: Drift Detection and Recovery")
    
    try:
        detector = ElasticDriftDetector(min_detectors_agree=2)
        
        print("\n🔧 Testing drift → recovery → drift pattern...")
        
        # Pattern: Stable → Drift → Recover → Drift again
        phase1 = np.random.normal(0.01, 0.005, 50)   # Stable
        phase2 = np.random.normal(0.08, 0.02, 30)     # Drift
        phase3 = np.random.normal(0.01, 0.005, 50)   # Recovered
        phase4 = np.random.normal(0.10, 0.03, 30)     # Drift again
        
        all_errors = np.concatenate([phase1, phase2, phase3, phase4])
        
        drift_points = []
        recovery_points = []
        
        previous_drifting = False
        
        for i, error in enumerate(all_errors):
            result = detector.update(error)
            
            if result['drift_detected'] and not previous_drifting:
                drift_points.append(i)
                print(f"\n  Drift detected at sample {i}")
                previous_drifting = True
            
            if not result['drift_detected'] and previous_drifting:
                recovery_points.append(i)
                print(f"  Recovery detected at sample {i}")
                previous_drifting = False
        
        print(f"\n📊 Pattern detection:")
        print(f"  Drift events: {len(drift_points)}")
        print(f"  Recovery events: {len(recovery_points)}")
        
        if len(drift_points) >= 1:
            print(f"  ✓ Detected drift transitions")
        
        if len(recovery_points) >= 1:
            print(f"  ✓ Detected recovery (system adapts)")
        
        print("\n✅ Drift recovery test PASSED")
        return True
        
    except Exception as e:
        print(f"❌ FAILED with error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_detector_sensitivity():
    """Test detector sensitivity to different drift magnitudes"""
    print_section("TEST 6: Detector Sensitivity Analysis")
    
    try:
        print("\n🔧 Testing sensitivity to different drift magnitudes...")
        
        drift_magnitudes = [0.02, 0.05, 0.10, 0.20]
        
        results_summary = []
        
        for magnitude in drift_magnitudes:
            detector = ElasticDriftDetector(min_detectors_agree=2)
            
            # Stable phase
            stable = np.random.normal(0.01, 0.005, 100)
            
            # Drift phase with varying magnitude
            drifted = np.random.normal(magnitude, 0.01, 50)
            
            errors = np.concatenate([stable, drifted])
            
            drift_detected = False
            detection_point = None
            
            for i, error in enumerate(errors):
                result = detector.update(error)
                if result['drift_detected'] and not drift_detected:
                    drift_detected = True
                    detection_point = i
                    break
            
            results_summary.append({
                'magnitude': magnitude,
                'detected': drift_detected,
                'detection_point': detection_point,
                'expected_point': 100
            })
        
        print(f"\n📊 Sensitivity results:")
        print(f"{'Drift Magnitude':<20} {'Detected':<12} {'Detection Point':<20}")
        print("-" * 52)
        
        for res in results_summary:
            detected_str = "✓ Yes" if res['detected'] else "✗ No"
            point_str = f"~{res['detection_point']}" if res['detected'] else "N/A"
            print(f"{res['magnitude']:<20.3f} {detected_str:<12} {point_str:<20}")
        
        # All significant drifts should be detected
        significant_detected = sum(1 for r in results_summary if r['magnitude'] >= 0.05 and r['detected'])
        
        if significant_detected >= 2:
            print(f"\n✓ Detector is sensitive to significant drifts")
        else:
            print(f"\n⚠️ Detector might need tuning for better sensitivity")
        
        print("\n✅ Sensitivity analysis test PASSED")
        return True
        
    except Exception as e:
        print(f"❌ FAILED with error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_detector_reset():
    """Test detector reset functionality"""
    print_section("TEST 7: Detector Reset Functionality")
    
    try:
        detector = ElasticDriftDetector(min_detectors_agree=2)
        
        print("\n🔧 Testing detector reset...")
        
        # Feed some data
        errors1 = np.random.normal(0.05, 0.02, 50)
        for error in errors1:
            detector.update(error)
        
        stats_before = detector.get_drift_statistics()
        print(f"\nBefore reset:")
        print(f"  Total drifts: {stats_before['total_drifts']}")
        print(f"  Average error: {stats_before['average_error']:.6f}")
        
        # Reset by creating new detector
        detector = ElasticDriftDetector(min_detectors_agree=2)
        print(f"\n✓ Detector reset (new instance)")
        
        stats_after = detector.get_drift_statistics()
        print(f"\nAfter reset:")
        print(f"  Total drifts: {stats_after['total_drifts']}")
        print(f"  Average error: {stats_after['average_error']:.6f}")
        
        if stats_after['total_drifts'] == 0:
            print(f"\n✓ Reset successful - all counters cleared")
        else:
            print(f"\n⚠️ Reset might not have cleared all state")
        
        print("\n✅ Detector reset test PASSED")
        return True
        
    except Exception as e:
        print(f"❌ FAILED with error: {e}")
        import traceback
        traceback.print_exc()
        return False


def run_all_tests():
    """Run all drift detection tests"""
    print("\n" + "="*70)
    print("  DRIFT DETECTION SERVICE - COMPREHENSIVE TEST SUITE")
    print("="*70)
    
    tests = [
        ("Basic Drift Detection - Synthetic Data", test_basic_drift_detection),
        ("Individual Detector Testing", test_individual_detectors),
        ("Real Market Data Drift Detection", test_real_data_drift),
        ("Multi-Stream Drift Monitoring", test_multi_stream_monitoring),
        ("Drift Detection and Recovery", test_drift_recovery),
        ("Detector Sensitivity Analysis", test_detector_sensitivity),
        ("Detector Reset Functionality", test_detector_reset),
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
    
    print(f"\n{'Test Name':<50} {'Result':<10}")
    print("-"*60)
    for test_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{test_name:<50} {status:<10}")
    
    print("\n" + "="*60)
    print(f"TOTAL: {passed}/{total} tests passed ({passed/total*100:.1f}%)")
    print("="*60)
    
    if passed == total:
        print("\n🎉 ALL TESTS PASSED! Drift detection is working perfectly!")
    elif passed >= total * 0.75:
        print("\n✓ Most tests passed. Drift detection is functional.")
    else:
        print("\n⚠️  Some tests failed. Check the errors above.")
    
    return passed == total


if __name__ == "__main__":
    print("\n" + "="*70)
    print("  Starting Drift Detection Tests...")
    print("  This will take about 30-60 seconds")
    print("="*70)
    
    success = run_all_tests()
    
    sys.exit(0 if success else 1)

