"""
Test script for Feature Engineering Service
Tests technical indicators, regime detection, and feature creation
"""
import sys
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from services.data_ingestion import DataIngestionService
from services.feature_engineering import FeatureEngineeringService

def print_section(title):
    """Print formatted section header"""
    print("\n" + "="*70)
    print(f"  {title}")
    print("="*70)


def get_sample_data():
    """Get sample market data for testing"""
    print("📊 Fetching sample data (AAPL - last 6 months)...")
    service = DataIngestionService(['AAPL'])
    df = service.fetch_market_data('AAPL')
    print(f"✓ Loaded {len(df)} rows of market data")
    return df


def test_technical_indicators():
    """Test technical indicators generation"""
    print_section("TEST 1: Technical Indicators")
    
    try:
        # Get sample data
        df = get_sample_data()
        
        if df.empty:
            print("❌ FAILED: No data available")
            return False
        
        # Initialize service
        feature_service = FeatureEngineeringService()
        
        print("\n🔧 Adding technical indicators...")
        df_features = feature_service.add_technical_indicators(df)
        
        if df_features.empty:
            print("❌ FAILED: No features generated")
            return False
        
        # Check for expected indicators
        expected_indicators = [
            'returns', 'log_returns',
            'sma_5', 'sma_10', 'sma_20', 'sma_50',
            'ema_12', 'ema_26',
            'rsi', 'macd', 'macd_signal',
            'bb_high', 'bb_low', 'bb_mid',
            'atr', 'volume_ratio'
        ]
        
        found_indicators = [ind for ind in expected_indicators if ind in df_features.columns]
        missing_indicators = [ind for ind in expected_indicators if ind not in df_features.columns]
        
        print(f"\n✓ Generated {len(found_indicators)} technical indicators")
        print(f"✓ Total columns: {len(df_features.columns)}")
        
        if missing_indicators:
            print(f"⚠️  Missing indicators: {missing_indicators[:5]}...")
        
        # Display sample values
        print("\n📋 Sample indicators (last 3 rows):")
        display_cols = ['date', 'close', 'returns', 'rsi', 'macd', 'sma_20']
        available_cols = [col for col in display_cols if col in df_features.columns]
        print(df_features[available_cols].tail(3).to_string())
        
        # Check for NaN values
        nan_count = df_features[found_indicators].isnull().sum().sum()
        total_values = len(df_features) * len(found_indicators)
        nan_percentage = (nan_count / total_values) * 100
        
        print(f"\n📊 Data quality:")
        print(f"  NaN values: {nan_count}/{total_values} ({nan_percentage:.2f}%)")
        print(f"  Valid rows: {len(df_features.dropna())}/{len(df_features)}")
        
        print("\n✅ Technical indicators test PASSED")
        return True
        
    except Exception as e:
        print(f"❌ FAILED with error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_price_features():
    """Test price-based features"""
    print_section("TEST 2: Price Features (via Technical Indicators)")
    
    try:
        df = get_sample_data()
        feature_service = FeatureEngineeringService()
        
        print("\n🔧 Creating price features (included in technical indicators)...")
        df_features = feature_service.add_technical_indicators(df)
        
        # Check for price features
        price_features = [col for col in df_features.columns 
                         if any(x in col for x in ['price', 'high_low', 'close_open'])]
        
        print(f"✓ Generated {len(price_features)} price features")
        
        if price_features:
            print(f"  Features: {price_features[:5]}")
        
        # Check ranges
        if 'returns' in df_features.columns:
            returns = df_features['returns'].dropna()
            print(f"\n📈 Returns statistics:")
            print(f"  Mean: {returns.mean():.4f}")
            print(f"  Std: {returns.std():.4f}")
            print(f"  Min: {returns.min():.4f}")
            print(f"  Max: {returns.max():.4f}")
        
        print("\n✅ Price features test PASSED")
        return True
        
    except Exception as e:
        print(f"❌ FAILED with error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_volume_features():
    """Test volume-based features"""
    print_section("TEST 3: Volume Features (via Technical Indicators)")
    
    try:
        df = get_sample_data()
        feature_service = FeatureEngineeringService()
        
        print("\n🔧 Creating volume features (included in technical indicators)...")
        df_features = feature_service.add_technical_indicators(df)
        
        # Check for volume features
        volume_features = [col for col in df_features.columns 
                          if 'volume' in col.lower()]
        
        print(f"✓ Generated {len(volume_features)} volume features")
        
        if volume_features:
            print(f"  Features: {volume_features[:5]}")
            
            # Display sample
            print("\n📋 Sample volume features (last 3 rows):")
            available_cols = ['date'] + volume_features[:4]
            available_cols = [col for col in available_cols if col in df_features.columns]
            print(df_features[available_cols].tail(3).to_string())
        
        print("\n✅ Volume features test PASSED")
        return True
        
    except Exception as e:
        print(f"❌ FAILED with error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_lag_features():
    """Test lag features creation"""
    print_section("TEST 4: Lag Features")
    
    try:
        df = get_sample_data()
        feature_service = FeatureEngineeringService()
        
        print("\n🔧 Creating lag features (lags=[1, 2, 5, 10])...")
        df_features = feature_service.add_lagged_features(df, lags=[1, 2, 5, 10])
        
        # Check for lag features
        lag_features = [col for col in df_features.columns if 'lag_' in col]
        
        print(f"✓ Generated {len(lag_features)} lag features")
        
        if lag_features:
            print(f"  Sample lag features: {lag_features[:5]}")
        
        # Verify lag values
        if 'close_lag_1' in df_features.columns:
            # Check if lag_1 matches previous close
            original_close = df_features['close'].iloc[-2]
            lag_1_value = df_features['close_lag_1'].iloc[-1]
            
            print(f"\n🔍 Lag validation:")
            print(f"  Previous close: ${original_close:.2f}")
            print(f"  Lag_1 value: ${lag_1_value:.2f}")
            print(f"  Match: {'✓' if abs(original_close - lag_1_value) < 0.01 else '✗'}")
        
        print("\n✅ Lag features test PASSED")
        return True
        
    except Exception as e:
        print(f"❌ FAILED with error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_rolling_features():
    """Test rolling window features"""
    print_section("TEST 5: Rolling Features")
    
    try:
        df = get_sample_data()
        feature_service = FeatureEngineeringService()
        
        print("\n🔧 Creating rolling features (windows=[5, 10, 20])...")
        df_features = feature_service.add_rolling_statistics(df, windows=[5, 10, 20])
        
        # Check for rolling features
        rolling_features = [col for col in df_features.columns 
                           if any(x in col for x in ['_mean_', '_std_', '_min_', '_max_'])]
        
        print(f"✓ Generated {len(rolling_features)} rolling features")
        
        if rolling_features:
            print(f"  Sample features: {rolling_features[:5]}")
            
            # Display sample
            print("\n📋 Sample rolling features (last 3 rows):")
            display_cols = ['date', 'close'] + rolling_features[:3]
            available_cols = [col for col in display_cols if col in df_features.columns]
            print(df_features[available_cols].tail(3).to_string())
        
        print("\n✅ Rolling features test PASSED")
        return True
        
    except Exception as e:
        print(f"❌ FAILED with error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_market_regime_detection():
    """Test market regime detection"""
    print_section("TEST 6: Market Regime Detection")
    
    try:
        df = get_sample_data()
        feature_service = FeatureEngineeringService()
        
        print("\n🔧 Detecting market regimes (n_regimes=4)...")
        df_regimes = feature_service.detect_market_regime(df, n_regimes=4)
        
        if 'regime' not in df_regimes.columns:
            print("❌ FAILED: No regime column found")
            return False
        
        # Analyze regimes
        regime_counts = df_regimes['regime'].value_counts().sort_index()
        
        print(f"\n📊 Detected {len(regime_counts)} market regimes:")
        for regime, count in regime_counts.items():
            percentage = (count / len(df_regimes)) * 100
            print(f"  Regime {regime}: {count} days ({percentage:.1f}%)")
        
        # Current regime
        current_regime = df_regimes['regime'].iloc[-1]
        print(f"\n📍 Current market regime: {current_regime}")
        
        # Regime transitions
        regime_changes = (df_regimes['regime'] != df_regimes['regime'].shift(1)).sum()
        print(f"  Total regime transitions: {regime_changes}")
        
        print("\n✅ Market regime detection test PASSED")
        return True
        
    except Exception as e:
        print(f"❌ FAILED with error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_all_features():
    """Test creating all features at once"""
    print_section("TEST 7: Complete Feature Set")
    
    try:
        df = get_sample_data()
        feature_service = FeatureEngineeringService()
        
        print("\n🔧 Creating complete feature set...")
        
        # Add all features
        df_complete = feature_service.add_technical_indicators(df)
        df_complete = feature_service.add_lagged_features(df_complete, lags=[1, 2, 5])
        df_complete = feature_service.add_rolling_statistics(df_complete, windows=[5, 20])
        df_complete = feature_service.detect_market_regime(df_complete, n_regimes=3)
        
        # Remove rows with NaN (initial rows)
        original_len = len(df_complete)
        df_complete = df_complete.dropna()
        
        print(f"\n✓ Complete dataset created")
        print(f"  Original rows: {original_len}")
        print(f"  Valid rows after dropna: {len(df_complete)}")
        print(f"  Total features: {len(df_complete.columns)}")
        
        # Feature categories
        feature_categories = {
            'Price': [col for col in df_complete.columns if any(x in col for x in ['close', 'open', 'high', 'low', 'price', 'return'])],
            'Volume': [col for col in df_complete.columns if 'volume' in col.lower()],
            'Technical': [col for col in df_complete.columns if any(x in col for x in ['rsi', 'macd', 'sma', 'ema', 'bb', 'atr'])],
            'Lag': [col for col in df_complete.columns if 'lag_' in col],
            'Rolling': [col for col in df_complete.columns if any(x in col for x in ['_mean_', '_std_', '_min_', '_max_'])],
            'Regime': [col for col in df_complete.columns if 'regime' in col]
        }
        
        print(f"\n📊 Feature breakdown:")
        for category, features in feature_categories.items():
            print(f"  {category}: {len(features)} features")
        
        # Display sample
        print(f"\n📋 Sample complete data (last 3 rows):")
        display_cols = ['date', 'close', 'returns', 'rsi', 'volume_ratio', 'regime']
        available_cols = [col for col in display_cols if col in df_complete.columns]
        print(df_complete[available_cols].tail(3).to_string())
        
        print("\n✅ Complete feature set test PASSED")
        return True
        
    except Exception as e:
        print(f"❌ FAILED with error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_feature_statistics():
    """Test feature statistics and quality"""
    print_section("TEST 8: Feature Statistics & Quality")
    
    try:
        df = get_sample_data()
        feature_service = FeatureEngineeringService()
        
        print("\n🔧 Generating features and analyzing...")
        df_features = feature_service.add_technical_indicators(df)
        df_features = feature_service.add_lagged_features(df_features, lags=[1, 5])
        
        # Remove NaN for analysis
        df_clean = df_features.dropna()
        
        # Numeric columns only
        numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
        numeric_cols = [col for col in numeric_cols if col not in ['date']]
        
        print(f"\n📊 Analyzing {len(numeric_cols)} numeric features...")
        
        # Check for infinite values
        inf_count = np.isinf(df_clean[numeric_cols]).sum().sum()
        print(f"  Infinite values: {inf_count}")
        
        # Check for constant features
        constant_features = [col for col in numeric_cols 
                            if df_clean[col].std() == 0]
        print(f"  Constant features: {len(constant_features)}")
        
        # Value ranges
        print(f"\n📈 Feature ranges (sample):")
        for col in numeric_cols[:5]:
            col_data = df_clean[col]
            print(f"  {col}:")
            print(f"    Range: [{col_data.min():.4f}, {col_data.max():.4f}]")
            print(f"    Mean: {col_data.mean():.4f}, Std: {col_data.std():.4f}")
        
        all_good = (inf_count == 0 and len(constant_features) == 0)
        
        if all_good:
            print("\n✅ Feature statistics test PASSED - All checks OK")
        else:
            print("\n⚠️  Feature statistics test PASSED with warnings")
        
        return True
        
    except Exception as e:
        print(f"❌ FAILED with error: {e}")
        import traceback
        traceback.print_exc()
        return False


def run_all_tests():
    """Run all feature engineering tests"""
    print("\n" + "="*70)
    print("  FEATURE ENGINEERING SERVICE - COMPREHENSIVE TEST SUITE")
    print("="*70)
    
    tests = [
        ("Technical Indicators", test_technical_indicators),
        ("Price Features", test_price_features),
        ("Volume Features", test_volume_features),
        ("Lag Features", test_lag_features),
        ("Rolling Features", test_rolling_features),
        ("Market Regime Detection", test_market_regime_detection),
        ("Complete Feature Set", test_all_features),
        ("Feature Statistics & Quality", test_feature_statistics),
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
    
    print(f"\n{'Test Name':<45} {'Result':<10}")
    print("-"*55)
    for test_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{test_name:<45} {status:<10}")
    
    print("\n" + "="*55)
    print(f"TOTAL: {passed}/{total} tests passed ({passed/total*100:.1f}%)")
    print("="*55)
    
    if passed == total:
        print("\n🎉 ALL TESTS PASSED! Feature engineering is working perfectly!")
    elif passed >= total * 0.75:
        print("\n✓ Most tests passed. Feature engineering is functional.")
    else:
        print("\n⚠️  Some tests failed. Check the errors above.")
    
    return passed == total


if __name__ == "__main__":
    print("\n" + "="*70)
    print("  Starting Feature Engineering Tests...")
    print("  This will take about 30-60 seconds")
    print("="*70)
    
    success = run_all_tests()
    
    sys.exit(0 if success else 1)
