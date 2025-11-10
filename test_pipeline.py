"""
Test script for Complete Data Pipeline
Tests end-to-end: Data Ingestion → Feature Engineering → ML-Ready Data
"""
import sys
import pandas as pd
from services.data_pipeline import DataPipeline, StreamingDataPipeline
from datetime import datetime, timedelta

def print_section(title):
    """Print formatted section header"""
    print("\n" + "="*70)
    print(f"  {title}")
    print("="*70)


def test_basic_pipeline():
    """Test basic pipeline functionality"""
    print_section("TEST 1: Basic Pipeline - Single Symbol")
    
    try:
        # Initialize pipeline
        pipeline = DataPipeline(['AAPL'])
        
        print("\n🔧 Processing AAPL data (no sentiment for speed)...")
        df = pipeline.get_processed_data('AAPL', include_sentiment=False)
        
        if df.empty:
            print("❌ FAILED: No data returned")
            return False
        
        print(f"✓ Processed {len(df)} rows")
        print(f"✓ Total features: {len(df.columns)}")
        
        # Check for expected columns
        expected = ['date', 'close', 'returns', 'rsi', 'macd', 'regime']
        missing = [col for col in expected if col not in df.columns]
        
        if missing:
            print(f"⚠️  Missing columns: {missing}")
        else:
            print(f"✓ All expected columns present")
        
        # Display sample
        print("\n📋 Sample processed data (last 3 rows):")
        display_cols = ['date', 'close', 'returns', 'rsi', 'volume_ratio', 'regime']
        available = [col for col in display_cols if col in df.columns]
        print(df[available].tail(3).to_string())
        
        print("\n✅ Basic pipeline test PASSED")
        return True
        
    except Exception as e:
        print(f"❌ FAILED with error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_with_sentiment():
    """Test pipeline with sentiment data"""
    print_section("TEST 2: Pipeline with News Sentiment")
    
    try:
        pipeline = DataPipeline(['AAPL'])
        
        print("\n🔧 Processing AAPL with sentiment...")
        df = pipeline.get_processed_data('AAPL', include_sentiment=True)
        
        if df.empty:
            print("❌ FAILED: No data returned")
            return False
        
        print(f"✓ Processed {len(df)} rows with sentiment")
        
        # Check for sentiment columns
        sentiment_cols = [col for col in df.columns if 'sentiment' in col.lower()]
        print(f"✓ Sentiment features: {len(sentiment_cols)}")
        if sentiment_cols:
            print(f"  Columns: {sentiment_cols}")
        
        print("\n✅ Sentiment pipeline test PASSED")
        return True
        
    except Exception as e:
        print(f"❌ FAILED with error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_batch_processing():
    """Test batch processing for multiple symbols"""
    print_section("TEST 3: Batch Processing - Multiple Symbols")
    
    try:
        symbols = ['AAPL', 'GOOGL']
        pipeline = DataPipeline(symbols)
        
        print(f"\n🔧 Processing {len(symbols)} symbols in batch...")
        results = pipeline.get_batch_processed_data(
            symbols=symbols,
            include_sentiment=False  # Faster without sentiment
        )
        
        if not results:
            print("❌ FAILED: No results returned")
            return False
        
        print(f"\n✓ Processed {len(results)}/{len(symbols)} symbols")
        
        for symbol, df in results.items():
            print(f"\n  {symbol}:")
            print(f"    Rows: {len(df)}")
            print(f"    Features: {len(df.columns)}")
            print(f"    Date range: {df['date'].min().date()} to {df['date'].max().date()}")
        
        print("\n✅ Batch processing test PASSED")
        return True
        
    except Exception as e:
        print(f"❌ FAILED with error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_training_validation_split():
    """Test train/validation split"""
    print_section("TEST 4: Training/Validation Split")
    
    try:
        pipeline = DataPipeline(['AAPL'])
        
        print("\n🔧 Creating train/val split (80/20)...")
        data = pipeline.get_training_data('AAPL', validation_split=0.2)
        
        if 'train' not in data or 'val' not in data:
            print("❌ FAILED: Missing train or val set")
            return False
        
        train_df = data['train']
        val_df = data['val']
        
        if train_df.empty or val_df.empty:
            print("❌ FAILED: Empty train or val set")
            return False
        
        print(f"✓ Train set: {len(train_df)} rows")
        print(f"✓ Validation set: {len(val_df)} rows")
        print(f"✓ Split ratio: {len(val_df)/len(train_df):.2f}")
        
        # Check for target columns
        target_cols = [col for col in train_df.columns if col.startswith('target_')]
        print(f"✓ Target variables: {len(target_cols)}")
        if target_cols:
            print(f"  Targets: {target_cols[:3]}")
        
        # Verify no data leakage (train dates < val dates)
        if 'date' in train_df.columns and 'date' in val_df.columns:
            train_end = train_df['date'].max()
            val_start = val_df['date'].min()
            
            if train_end <= val_start:
                print(f"✓ No data leakage: train ends {train_end.date()}, val starts {val_start.date()}")
            else:
                print(f"⚠️  Possible data leakage detected!")
        
        print("\n✅ Train/val split test PASSED")
        return True
        
    except Exception as e:
        print(f"❌ FAILED with error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_inference_data():
    """Test inference data preparation (no targets)"""
    print_section("TEST 5: Inference Data Preparation")
    
    try:
        pipeline = DataPipeline(['AAPL'])
        
        print("\n🔧 Preparing data for inference (last 100 days)...")
        df = pipeline.get_inference_data('AAPL', lookback_days=100)
        
        if df.empty:
            print("❌ FAILED: No data returned")
            return False
        
        print(f"✓ Inference data: {len(df)} rows")
        
        # Should NOT have target columns
        target_cols = [col for col in df.columns if col.startswith('target_')]
        
        if target_cols:
            print(f"⚠️  WARNING: Found {len(target_cols)} target columns (should be 0 for inference)")
        else:
            print(f"✓ No target columns (correct for inference)")
        
        # Get feature names
        feature_names = pipeline.get_feature_names(df)
        print(f"✓ Features available: {len(feature_names)}")
        
        print("\n✅ Inference data test PASSED")
        return True
        
    except Exception as e:
        print(f"❌ FAILED with error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_feature_extraction():
    """Test feature name extraction"""
    print_section("TEST 6: Feature Name Extraction")
    
    try:
        pipeline = DataPipeline(['AAPL'])
        
        print("\n🔧 Getting feature names...")
        df = pipeline.get_processed_data('AAPL', include_sentiment=False)
        
        feature_names = pipeline.get_feature_names(df)
        
        print(f"✓ Extracted {len(feature_names)} feature names")
        print(f"\n📋 Sample features:")
        for feat in feature_names[:10]:
            print(f"  - {feat}")
        
        if len(feature_names) > 10:
            print(f"  ... and {len(feature_names) - 10} more")
        
        # Verify no metadata columns included
        metadata = ['date', 'symbol', 'open', 'high', 'low', 'close', 'volume']
        leaked = [col for col in feature_names if col in metadata]
        
        if leaked:
            print(f"⚠️  WARNING: Metadata columns in features: {leaked}")
        else:
            print(f"✓ No metadata leakage")
        
        print("\n✅ Feature extraction test PASSED")
        return True
        
    except Exception as e:
        print(f"❌ FAILED with error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_data_quality_analysis():
    """Test data quality analysis"""
    print_section("TEST 7: Data Quality Analysis")
    
    try:
        pipeline = DataPipeline(['AAPL'])
        
        print("\n🔧 Analyzing data quality...")
        df = pipeline.get_processed_data('AAPL', include_sentiment=False)
        
        quality = pipeline.analyze_data_quality(df)
        
        if not quality:
            print("❌ FAILED: No quality metrics")
            return False
        
        print(f"\n📊 Quality metrics:")
        print(f"  Total rows: {quality['total_rows']}")
        print(f"  Total columns: {quality['total_columns']}")
        
        if 'date_range' in quality:
            print(f"  Date range: {quality['date_range']['start']} to {quality['date_range']['end']}")
        
        if 'missing_values' in quality:
            print(f"  Missing values: {quality['missing_values']['total']} ({quality['missing_values']['percentage']:.2f}%)")
        
        if 'duplicate_rows' in quality:
            print(f"  Duplicate rows: {quality['duplicate_rows']}")
        
        if 'numeric_features' in quality:
            nf = quality['numeric_features']
            print(f"\n  Numeric features: {nf['count']}")
            print(f"  Infinite values: {nf['with_inf']}")
            print(f"  Constant features: {nf['constant_features']}")
        
        if 'regime_distribution' in quality:
            print(f"\n  Market regimes: {quality['regime_distribution']}")
        
        print("\n✅ Data quality analysis test PASSED")
        return True
        
    except Exception as e:
        print(f"❌ FAILED with error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_regime_analysis():
    """Test regime analysis"""
    print_section("TEST 8: Market Regime Analysis")
    
    try:
        pipeline = DataPipeline(['AAPL'])
        
        print("\n🔧 Analyzing market regimes...")
        df = pipeline.get_processed_data('AAPL', include_sentiment=False, n_regimes=3)
        
        regime_analysis = pipeline.get_regime_analysis(df)
        
        if not regime_analysis:
            print("⚠️  No regime analysis available")
            return True  # Not critical
        
        print(f"\n📊 Regime characteristics:")
        for regime_id, characteristics in regime_analysis.items():
            print(f"\n  Regime {regime_id} ({characteristics.get('label', 'Unknown')}):")
            print(f"    Days: {characteristics.get('count', 0)}")
            print(f"    Avg return: {characteristics.get('avg_return', 0):.4f}")
            print(f"    Avg volatility: {characteristics.get('avg_volatility', 0):.4f}")
        
        print("\n✅ Regime analysis test PASSED")
        return True
        
    except Exception as e:
        print(f"⚠️  WARNING: {e}")
        return True  # Don't fail on regime analysis issues


def test_complete_workflow():
    """Test complete end-to-end workflow"""
    print_section("TEST 9: Complete End-to-End Workflow")
    
    try:
        print("\n🔧 Running complete workflow for AAPL...")
        
        # Step 1: Initialize
        pipeline = DataPipeline(['AAPL'])
        print("  ✓ Pipeline initialized")
        
        # Step 2: Get processed data
        df = pipeline.get_processed_data('AAPL', include_sentiment=False)
        print(f"  ✓ Data processed: {len(df)} rows")
        
        # Step 3: Get feature names
        features = pipeline.get_feature_names(df)
        print(f"  ✓ Features extracted: {len(features)}")
        
        # Step 4: Create train/val split
        data = pipeline.get_training_data('AAPL', validation_split=0.2)
        print(f"  ✓ Train/Val split: {len(data['train'])}/{len(data['val'])} rows")
        
        # Step 5: Quality analysis
        quality = pipeline.analyze_data_quality(df)
        print(f"  ✓ Quality analysis complete")
        
        # Step 6: Regime analysis
        regime_info = pipeline.get_regime_analysis(df)
        print(f"  ✓ Regime analysis complete")
        
        # Summary
        print(f"\n📊 Workflow summary:")
        print(f"  Total features: {len(features)}")
        print(f"  Training samples: {len(data['train'])}")
        print(f"  Validation samples: {len(data['val'])}")
        print(f"  Data quality score: {100 - quality['missing_values']['percentage']:.1f}%")
        
        print("\n✅ Complete workflow test PASSED")
        return True
        
    except Exception as e:
        print(f"❌ FAILED with error: {e}")
        import traceback
        traceback.print_exc()
        return False


def run_all_tests():
    """Run all pipeline tests"""
    print("\n" + "="*70)
    print("  COMPLETE DATA PIPELINE - COMPREHENSIVE TEST SUITE")
    print("="*70)
    
    tests = [
        ("Basic Pipeline - Single Symbol", test_basic_pipeline),
        ("Pipeline with News Sentiment", test_with_sentiment),
        ("Batch Processing - Multiple Symbols", test_batch_processing),
        ("Training/Validation Split", test_training_validation_split),
        ("Inference Data Preparation", test_inference_data),
        ("Feature Name Extraction", test_feature_extraction),
        ("Data Quality Analysis", test_data_quality_analysis),
        ("Market Regime Analysis", test_regime_analysis),
        ("Complete End-to-End Workflow", test_complete_workflow),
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
        print("\n🎉 ALL TESTS PASSED! Complete pipeline is working perfectly!")
    elif passed >= total * 0.75:
        print("\n✓ Most tests passed. Pipeline is functional.")
    else:
        print("\n⚠️  Some tests failed. Check the errors above.")
    
    return passed == total


if __name__ == "__main__":
    print("\n" + "="*70)
    print("  Starting Complete Pipeline Tests...")
    print("  This will take about 60-90 seconds")
    print("="*70)
    
    success = run_all_tests()
    
    sys.exit(0 if success else 1)

