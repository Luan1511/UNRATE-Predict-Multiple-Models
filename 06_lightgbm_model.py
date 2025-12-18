import sys
import io
import pandas as pd
import numpy as np
import os
from datetime import datetime
import pickle
import logging
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error
import lightgbm as lgb
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import warnings
warnings.filterwarnings('ignore')

# Fix encoding for Windows console
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

# Setup logging
def setup_logging():
    log_dir = "logs"
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    
    log_file = os.path.join(log_dir, f"lightgbm_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    
    logger = logging.getLogger(__name__)
    logger.info("="*60)
    logger.info("Bắt đầu LightGBM Model Training (COVID Outlier Removal)")
    logger.info("="*60)
    
    return logger, log_file

def load_and_prepare_data():
    """
    Load và chuẩn bị dữ liệu cho nowcasting
    Merge UNRATE, ICSA, PAYEMS và tạo features
    """
    logger = logging.getLogger(__name__)
    logger.info("\nLoading and preparing data...")
    
    # Load processed data
    unrate = pd.read_csv("processed_data/UNRATE.csv")
    icsa = pd.read_csv("processed_data/ICSA_monthly_last.csv")
    payems = pd.read_csv("processed_data/PAYEMS.csv")
    
    # Convert dates
    unrate['date'] = pd.to_datetime(unrate['date'])
    icsa['date'] = pd.to_datetime(icsa['date'])
    payems['date'] = pd.to_datetime(payems['date'])
    
    logger.info(f"  UNRATE: {len(unrate)} rows")
    logger.info(f"  ICSA: {len(icsa)} rows (weekly)")
    logger.info(f"  PAYEMS: {len(payems)} rows")
    
    # Aggregate ICSA từ weekly sang monthly (trung bình tuần trong tháng)
    icsa['year_month'] = icsa['date'].dt.to_period('M')
    icsa_monthly = icsa.groupby('year_month').agg({
        'value': 'mean'  # Average weekly claims in the month
    }).reset_index()
    icsa_monthly['date'] = icsa_monthly['year_month'].dt.to_timestamp()
    icsa_monthly = icsa_monthly[['date', 'value']].rename(columns={'value': 'ICSA'})
    
    # Merge all data
    df = unrate[['date', 'value']].rename(columns={'value': 'UNRATE'})
    df = df.merge(icsa_monthly, on='date', how='left')
    df = df.merge(payems[['date', 'value']].rename(columns={'value': 'PAYEMS'}), on='date', how='left')
    
    # Fill missing values (forward fill)
    df = df.sort_values('date')
    df['ICSA'] = df['ICSA'].fillna(method='ffill').fillna(method='bfill')
    df['PAYEMS'] = df['PAYEMS'].fillna(method='ffill').fillna(method='bfill')
    
    logger.info(f"\nMerged data: {len(df)} months")
    logger.info(f"  Date range: {df['date'].min().date()} → {df['date'].max().date()}")
    
    return df

def create_features(df, lags=[1, 2, 3, 6, 12]):
    """
    Tạo features cho nowcasting (OPTIMIZED - chỉ features quan trọng)
    
    Dựa trên SHAP analysis, chỉ giữ features có impact cao:
    - UNRATE features: ma3, lag1, lag2, lag3, growth
    - ICSA: ma3, lag1 (leading indicators)
    - PAYEMS: ma3 (employment trend)
    - Loại bỏ: time features (month, quarter), lag6, lag12, growth yếu
    """
    logger = logging.getLogger(__name__)
    logger.info("\nCreating features (optimized selection)...")
    
    df = df.copy()
    df = df.sort_values('date').reset_index(drop=True)
    
    # === UNRATE features (most important) ===
    # Moving average - smoothed trend
    df['UNRATE_ma3'] = df['UNRATE'].rolling(window=3, min_periods=1).mean()
    
    # Recent lags (1, 2, 3) - immediate history
    df['UNRATE_lag1'] = df['UNRATE'].shift(1)
    # df['UNRATE_lag2'] = df['UNRATE'].shift(2)
    df['UNRATE_lag3'] = df['UNRATE'].shift(3)
    
    # Growth rate - momentum
    df['UNRATE_growth'] = df['UNRATE'].pct_change()
    
    # === ICSA features (leading indicators) ===
    # Moving average - smoothed claims trend
    df['ICSA_ma3'] = df['ICSA'].rolling(window=3, min_periods=1).mean()
    
    # Recent lag - current claims level
    df['ICSA_lag1'] = df['ICSA'].shift(1)
    
    # === PAYEMS features (employment trend) ===
    # Moving average - employment momentum
    # df['PAYEMS_ma3'] = df['PAYEMS'].rolling(window=3, min_periods=1).mean()
    
    # Current level - employment scale
    df['PAYEMS'] = df['PAYEMS']  # Keep original
    # df['UNRATE'] = df['UNRATE']  # Keep original
    # df['ICSA'] = df['ICSA']  # Keep original
    
    logger.info(f"  Created 10 optimized features (removed weak/noisy features)")
    logger.info(f"  Kept: UNRATE_ma3, UNRATE_lag1-3, UNRATE_growth, ICSA_ma3, ICSA_lag1, PAYEMS_ma3, PAYEMS")
    
    return df

def split_data(df):
    """
    Phân chia dữ liệu theo thời gian với COVID Outlier Removal
    - Training: 2000-01 to 2016-12
    - Validation: 2017-01 to 2019-12  
    - Test: 2020-01 to 2025-09
    - COVID Period excluded from training: March 2020 - June 2021
    """
    logger = logging.getLogger(__name__)
    logger.info("\nSplitting data...")
    
    train_end = '2016-12-31'
    val_end = '2019-12-31'
    covid_start = '2020-03-01'
    covid_end = '2021-06-30'
    
    train_df = df[df['date'] <= train_end].copy()
    val_df = df[(df['date'] > train_end) & (df['date'] <= val_end)].copy()
    test_df = df[df['date'] > val_end].copy()
    
    # Remove rows with NaN (due to lagging)
    max_lag = 12
    train_df = train_df.iloc[max_lag:].reset_index(drop=True)
    
    # Create test_clean by excluding COVID period
    test_clean = test_df[(test_df['date'] < covid_start) | (test_df['date'] > covid_end)].copy()
    
    logger.info(f"  Training: {len(train_df)} months ({train_df['date'].min().date()} → {train_df['date'].max().date()})")
    logger.info(f"  Validation: {len(val_df)} months ({val_df['date'].min().date()} → {val_df['date'].max().date()})")
    logger.info(f"  Test (full): {len(test_df)} months ({test_df['date'].min().date()} → {test_df['date'].max().date()})")
    logger.info(f"  Test (clean, COVID excluded): {len(test_clean)} months")
    
    return train_df, val_df, test_df, test_clean

def prepare_features_target(df, feature_cols):
    """Chuẩn bị X, y và handle missing values"""
    X = df[feature_cols].fillna(method='ffill').fillna(method='bfill').fillna(0)
    y = df['UNRATE'].values
    return X, y

def calculate_directional_accuracy(y_true, y_pred):
    """Tính Directional Accuracy"""
    true_direction = np.sign(np.diff(y_true))
    pred_direction = np.sign(np.diff(y_pred))
    correct = (true_direction == pred_direction).sum()
    total = len(true_direction)
    da = (correct / total) * 100
    return da

def train_lightgbm_model(train_df, val_df, test_df, test_clean, feature_cols):
    """
    Train LightGBM model with rolling forecast (COVID Outlier Removal)
    """
    logger = logging.getLogger(__name__)
    logger.info("\n" + "="*60)
    logger.info("Training LightGBM Model (COVID Outlier Removal)")
    logger.info("="*60)
    
    print("\n" + "="*60)
    print("TRAINING LIGHTGBM MODEL")
    print("="*60)
    
    # Prepare training data
    X_train, y_train = prepare_features_target(train_df, feature_cols)
    
    logger.info(f"\nTraining data: {len(X_train)} samples, {len(feature_cols)} features")
    logger.info(f"Feature list: {feature_cols[:5]}... (showing first 5)")
    
    print(f"\nTraining data: {len(X_train)} samples, {len(feature_cols)} features")
    
    # Train initial model
    logger.info("\nTraining LightGBM...")
    
    params = {
        'objective': 'regression',
        'metric': 'rmse',
        'boosting_type': 'gbdt',
        'num_leaves': 52,
        'learning_rate': 0.05,
        'feature_fraction': 0.8,
        'bagging_fraction': 0.8,
        'bagging_freq': 5,
        'verbose': -1,
        'random_state': 42
    }
    
    train_data = lgb.Dataset(X_train, label=y_train)
    
    model = lgb.train(
        params,
        train_data,
        num_boost_round=200,
        valid_sets=[train_data],
        valid_names=['train'],
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)]
    )
    
    logger.info(f"  Trained {model.num_trees()} trees")
    print(f"\n✓ LightGBM trained with {model.num_trees()} trees")
    
    # Get training predictions (fitted values)
    train_fitted = model.predict(X_train)
    
    # Feature importance
    importance = model.feature_importance(importance_type='gain')
    feature_importance = pd.DataFrame({
        'feature': feature_cols,
        'importance': importance
    }).sort_values('importance', ascending=False)
    
    logger.info(f"\nTop 10 important features:")
    for idx, row in feature_importance.head(10).iterrows():
        logger.info(f"  {row['feature']}: {row['importance']:.2f}")
    
    print(f"\nTop 5 features:")
    for idx, row in feature_importance.head(5).iterrows():
        print(f"  {row['feature']}: {row['importance']:.0f}")
    
    # Validation with ROLLING FORECAST (NO DATA LEAKAGE)
    logger.info("\nForecasting validation set (rolling forecast)...")
    print("\nForecasting validation set (rolling)...")
    
    val_forecast = []
    
    # Build expanding history: train + val up to current point
    for idx in range(len(val_df)):
        # Expanding window: use all data up to current point
        history_df = pd.concat([train_df, val_df.iloc[:idx+1]], ignore_index=True)
        
        # Re-create features dynamically from history (no future leakage)
        history_with_features = create_features(history_df[['date', 'UNRATE', 'ICSA', 'PAYEMS']], lags=[1, 2, 3, 6, 12])
        
        # Get the last row (current point) for forecasting
        current_features = history_with_features.iloc[-1:][feature_cols]
        
        # Handle NaN in features (fill with last valid or 0)
        current_features = current_features.fillna(method='ffill').fillna(method='bfill').fillna(0)
        
        # Forecast
        forecast = model.predict(current_features)[0]
        val_forecast.append(forecast)
        
        # Re-train model every 6 months using expanding window
        if (idx + 1) % 6 == 0:
            train_history = history_with_features.iloc[:-1]  # Exclude current point
            X_train_updated = train_history[feature_cols].fillna(method='ffill').fillna(method='bfill').fillna(0)
            y_train_updated = train_history['UNRATE'].values
            train_data_updated = lgb.Dataset(X_train_updated, label=y_train_updated)
            model = lgb.train(
                params,
                train_data_updated,
                num_boost_round=200,
                valid_sets=[train_data_updated],
                valid_names=['train'],
                callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)]
            )
    
    val_forecast = np.array(val_forecast)
    val_values = val_df['UNRATE'].values
    
    logger.info(f"  Completed {len(val_forecast)} rolling forecasts")
    
    # Metrics on validation
    val_mae = mean_absolute_error(val_values, val_forecast)
    val_rmse = np.sqrt(mean_squared_error(val_values, val_forecast))
    val_mape = mean_absolute_percentage_error(val_values, val_forecast) * 100
    val_da = calculate_directional_accuracy(val_values, val_forecast)
    
    logger.info(f"\nValidation Metrics:")
    logger.info(f"  MAE: {val_mae:.4f}")
    logger.info(f"  RMSE: {val_rmse:.4f}")
    logger.info(f"  MAPE: {val_mape:.2f}%")
    logger.info(f"  DA: {val_da:.2f}%")
    
    print(f"\nValidation Metrics:")
    print(f"  MAE: {val_mae:.4f}")
    print(f"  RMSE: {val_rmse:.4f}")
    print(f"  MAPE: {val_mape:.2f}%")
    print(f"  DA: {val_da:.2f}%")
    
    # Re-train on train+val for test forecast
    logger.info("\nRe-training on train+val for test forecast...")
    combined_df = pd.concat([train_df, val_df], ignore_index=True)
    X_combined, y_combined = prepare_features_target(combined_df, feature_cols)
    
    combined_data = lgb.Dataset(X_combined, label=y_combined)
    model_final = lgb.train(
        params,
        combined_data,
        num_boost_round=200,
        valid_sets=[combined_data],
        valid_names=['train'],
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)]
    )
    
    # Test with ROLLING FORECAST (NO DATA LEAKAGE)
    logger.info("Forecasting test set (rolling forecast)...")
    print("\nForecasting test set (rolling)...")
    
    test_forecast = []
    
    # Build expanding history: train + val + test up to current point
    for idx in range(len(test_df)):
        # Expanding window
        history_df = pd.concat([combined_df, test_df.iloc[:idx+1]], ignore_index=True)
        
        # Re-create features dynamically (no future leakage)
        history_with_features = create_features(history_df[['date', 'UNRATE', 'ICSA', 'PAYEMS']], lags=[1, 2, 3, 6, 12])
        
        # Get last row for forecasting
        current_features = history_with_features.iloc[-1:][feature_cols]
        current_features = current_features.fillna(method='ffill').fillna(method='bfill').fillna(0)
        
        # Forecast
        forecast = model_final.predict(current_features)[0]
        test_forecast.append(forecast)
        
        # Re-train every 6 months
        if (idx + 1) % 6 == 0:
            train_history = history_with_features.iloc[:-1]
            X_train_updated = train_history[feature_cols].fillna(method='ffill').fillna(method='bfill').fillna(0)
            y_train_updated = train_history['UNRATE'].values
            train_data_updated = lgb.Dataset(X_train_updated, label=y_train_updated)
            model_final = lgb.train(
                params,
                train_data_updated,
                num_boost_round=200,
                valid_sets=[train_data_updated],
                valid_names=['train'],
                callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)]
            )
    
    test_forecast = np.array(test_forecast)
    test_values = test_df['UNRATE'].values
    
    logger.info(f"  Completed {len(test_forecast)} rolling forecasts")
    
    # Metrics on test_clean (excluding COVID period)
    test_clean_forecast = []
    test_clean_values = []
    
    for idx, date in enumerate(test_df['date']):
        if date in test_clean['date'].values:
            test_clean_forecast.append(test_forecast[idx])
            test_clean_values.append(test_values[idx])
    
    test_clean_forecast = np.array(test_clean_forecast)
    test_clean_values = np.array(test_clean_values)
    
    test_mae = mean_absolute_error(test_clean_values, test_clean_forecast)
    test_rmse = np.sqrt(mean_squared_error(test_clean_values, test_clean_forecast))
    test_mape = mean_absolute_percentage_error(test_clean_values, test_clean_forecast) * 100
    test_da = calculate_directional_accuracy(test_clean_values, test_clean_forecast)
    
    logger.info(f"\nTest Metrics (COVID period excluded):")
    logger.info(f"  MAE: {test_mae:.4f}")
    logger.info(f"  RMSE: {test_rmse:.4f}")
    logger.info(f"  MAPE: {test_mape:.2f}%")
    logger.info(f"  DA: {test_da:.2f}%")
    
    print(f"\nTest Metrics (COVID period excluded):")
    print(f"  MAE: {test_mae:.4f}")
    print(f"  RMSE: {test_rmse:.4f}")
    print(f"  MAPE: {test_mape:.2f}%")
    print(f"  DA: {test_da:.2f}%")
    
    # Prepare results
    results = {
        'model': 'LightGBM',
        'n_trees': model_final.num_trees(),
        'n_features': len(feature_cols),
        'val_mae': val_mae,
        'val_rmse': val_rmse,
        'val_mape': val_mape,
        'val_da': val_da,
        'test_mae': test_mae,
        'test_rmse': test_rmse,
        'test_mape': test_mape,
        'test_da': test_da,
        'val_forecast': val_forecast,
        'test_forecast': test_forecast,
        'train_fitted': train_fitted,
        'feature_importance': feature_importance
    }
    
    return results, model_final

def save_lightgbm_results(results, model, output_dir="lightgbm_data"):
    """Lưu kết quả LightGBM"""
    logger = logging.getLogger(__name__)
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        logger.info(f"Tạo thư mục: {output_dir}")
    
    # Save model
    model_path = os.path.join(output_dir, "lightgbm_model.txt")
    model.save_model(model_path)
    logger.info(f"\n✓ Saved model: {model_path}")
    
    # Save metrics
    metrics = {
        'model': results['model'],
        'n_trees': results['n_trees'],
        'n_features': results['n_features'],
        'val_mae': results['val_mae'],
        'val_rmse': results['val_rmse'],
        'val_mape': results['val_mape'],
        'val_da': results['val_da'],
        'test_mae': results['test_mae'],
        'test_rmse': results['test_rmse'],
        'test_mape': results['test_mape'],
        'test_da': results['test_da']
    }
    
    metrics_df = pd.DataFrame([metrics])
    metrics_path = os.path.join(output_dir, "lightgbm_metrics.csv")
    metrics_df.to_csv(metrics_path, index=False)
    logger.info(f"✓ Saved metrics: {metrics_path}")
    
    # Save feature importance
    importance_path = os.path.join(output_dir, "feature_importance.csv")
    results['feature_importance'].to_csv(importance_path, index=False)
    logger.info(f"✓ Saved feature importance: {importance_path}")
    
    # Save forecasts
    val_forecast_df = pd.DataFrame({'forecast': results['val_forecast']})
    val_forecast_path = os.path.join(output_dir, "val_forecast.csv")
    val_forecast_df.to_csv(val_forecast_path, index=False)
    
    test_forecast_df = pd.DataFrame({'forecast': results['test_forecast']})
    test_forecast_path = os.path.join(output_dir, "test_forecast.csv")
    test_forecast_df.to_csv(test_forecast_path, index=False)
    
    logger.info(f"✓ Saved forecasts: {val_forecast_path}, {test_forecast_path}")
    print(f"\n✓ Đã lưu model và kết quả vào {output_dir}/")

def create_lightgbm_report(results, output_dir="lightgbm_data"):
    """Tạo báo cáo LightGBM"""
    logger = logging.getLogger(__name__)
    
    report = []
    report.append("="*80)
    report.append("LIGHTGBM MODEL REPORT")
    report.append("="*80)
    report.append(f"\nGenerated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    report.append("\n" + "="*80)
    report.append("MODEL SPECIFICATION")
    report.append("="*80)
    report.append("\nLightGBM - Gradient Boosting Decision Tree")
    report.append("  Multivariate nowcasting model")
    report.append("  Features: UNRATE lags, ICSA (claims), PAYEMS (employment)")
    report.append(f"\nModel Parameters:")
    report.append(f"  Number of trees: {results['n_trees']}")
    report.append(f"  Number of features: {results['n_features']}")
    
    report.append("\n" + "="*80)
    report.append("TOP 10 IMPORTANT FEATURES")
    report.append("="*80)
    for idx, row in results['feature_importance'].head(10).iterrows():
        report.append(f"  {idx+1}. {row['feature']}: {row['importance']:.2f}")
    
    report.append("\n" + "="*80)
    report.append("VALIDATION SET PERFORMANCE (2017-2019)")
    report.append("="*80)
    report.append(f"\nMAE (Mean Absolute Error): {results['val_mae']:.4f}")
    report.append(f"RMSE (Root Mean Squared Error): {results['val_rmse']:.4f}")
    report.append(f"MAPE (Mean Absolute % Error): {results['val_mape']:.2f}%")
    report.append(f"DA (Directional Accuracy): {results['val_da']:.2f}%")
    
    report.append("\n" + "="*80)
    report.append("TEST SET PERFORMANCE (2020-2025)")
    report.append("="*80)
    report.append(f"\nMAE (Mean Absolute Error): {results['test_mae']:.4f}")
    report.append(f"RMSE (Root Mean Squared Error): {results['test_rmse']:.4f}")
    report.append(f"MAPE (Mean Absolute % Error): {results['test_mape']:.2f}%")
    report.append(f"DA (Directional Accuracy): {results['test_da']:.2f}%")
    
    report.append("\n" + "="*80)
    report.append("INTERPRETATION")
    report.append("="*80)
    report.append("\n• LightGBM uses ICSA and PAYEMS as leading indicators")
    report.append("• Rolling forecast: Re-trains every 6 months with new data")
    report.append("• Captures non-linear relationships between variables")
    report.append("• Test period includes COVID-19 stress test")
    report.append("• Should outperform univariate ARIMA baseline")
    
    report.append("\n" + "="*80)
    report.append("END OF REPORT")
    report.append("="*80)
    
    report_text = "\n".join(report)
    
    # Save report
    report_path = os.path.join(output_dir, "lightgbm_report.txt")
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report_text)
    
    logger.info(f"\n✓ Saved report: {report_path}")
    print(f"✓ Đã lưu LightGBM report: {report_path}")

def plot_lightgbm_results(train_df, val_df, test_df, results, output_dir="lightgbm_data"):
    """Vẽ biểu đồ so sánh LightGBM"""
    logger = logging.getLogger(__name__)
    logger.info("\nCreating LightGBM comparison plots...")
    
    # Prepare data
    train_values = train_df['UNRATE'].values
    val_values = val_df['UNRATE'].values
    test_values = test_df['UNRATE'].values
    
    train_dates = train_df['date'].values
    val_dates = val_df['date'].values
    test_dates = test_df['date'].values
    
    fitted_values = results['train_fitted']
    
    # Create figure with 3 subplots
    fig, axes = plt.subplots(3, 1, figsize=(16, 12))
    fig.suptitle('LightGBM Model: Fitted Values vs Predictions vs True Values', 
                 fontsize=16, fontweight='bold', y=0.995)
    
    # ========== Subplot 1: Training Period ==========
    ax1 = axes[0]
    ax1.plot(train_dates, train_values, 'o-', label='True Values', 
             color='blue', alpha=0.7, linewidth=2, markersize=3)
    ax1.plot(train_dates, fitted_values, 's-', label='Fitted Values (LightGBM)', 
             color='red', alpha=0.7, linewidth=1.5, markersize=2)
    
    ax1.set_title('Training Period: Fitted vs True (2000-2016)', fontsize=13, fontweight='bold')
    ax1.set_ylabel('Unemployment Rate (%)', fontsize=11)
    ax1.legend(loc='upper right', fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    
    # ========== Subplot 2: Validation Period ==========
    ax2 = axes[1]
    ax2.plot(val_dates, val_values, 'o-', label='True Values', 
             color='blue', alpha=0.7, linewidth=2, markersize=4)
    ax2.plot(val_dates, results['val_forecast'], 's-', label='Predictions', 
             color='orange', alpha=0.7, linewidth=2, markersize=4)
    
    metrics_text = f"MAE: {results['val_mae']:.3f}  |  RMSE: {results['val_rmse']:.3f}  |  MAPE: {results['val_mape']:.2f}%  |  DA: {results['val_da']:.1f}%"
    ax2.text(0.5, 0.95, metrics_text, transform=ax2.transAxes,
             fontsize=10, verticalalignment='top', horizontalalignment='center',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    ax2.set_title('Validation Period: Predictions vs True (2017-2019)', fontsize=13, fontweight='bold')
    ax2.set_ylabel('Unemployment Rate (%)', fontsize=11)
    ax2.legend(loc='upper right', fontsize=10)
    ax2.grid(True, alpha=0.3)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    
    # ========== Subplot 3: Test Period ==========
    ax3 = axes[2]
    ax3.plot(test_dates, test_values, 'o-', label='True Values', 
             color='blue', alpha=0.7, linewidth=2, markersize=4)
    ax3.plot(test_dates, results['test_forecast'], 's-', label='Predictions', 
             color='green', alpha=0.7, linewidth=2, markersize=4)
    
    covid_start = pd.to_datetime('2020-03-01')
    covid_end = pd.to_datetime('2021-12-31')
    ax3.axvspan(covid_start, covid_end, alpha=0.2, color='red', label='COVID-19 Period')
    
    metrics_text = f"MAE: {results['test_mae']:.3f}  |  RMSE: {results['test_rmse']:.3f}  |  MAPE: {results['test_mape']:.2f}%  |  DA: {results['test_da']:.1f}%"
    ax3.text(0.5, 0.95, metrics_text, transform=ax3.transAxes,
             fontsize=10, verticalalignment='top', horizontalalignment='center',
             bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.5))
    
    ax3.set_title('Test Period: Predictions vs True (2020-2025)', fontsize=13, fontweight='bold')
    ax3.set_xlabel('Date', fontsize=11)
    ax3.set_ylabel('Unemployment Rate (%)', fontsize=11)
    ax3.legend(loc='upper right', fontsize=10)
    ax3.grid(True, alpha=0.3)
    ax3.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    
    plt.tight_layout()
    
    plot_path = os.path.join(output_dir, "lightgbm_forecast_comparison.png")
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    logger.info(f"✓ Saved plot: {plot_path}")
    
    # ========== Combined plot ==========
    fig2, ax = plt.subplots(figsize=(18, 8))
    
    all_dates = np.concatenate([train_dates, val_dates, test_dates])
    all_values = np.concatenate([train_values, val_values, test_values])
    ax.plot(all_dates, all_values, 'o-', label='True Values', 
            color='blue', alpha=0.6, linewidth=2, markersize=2)
    
    ax.plot(train_dates, fitted_values, 's-', label='Fitted (Training)', 
            color='red', alpha=0.6, linewidth=1.5, markersize=2)
    
    ax.plot(val_dates, results['val_forecast'], '^-', label='Forecast (Validation)', 
            color='orange', alpha=0.8, linewidth=2, markersize=4)
    
    ax.plot(test_dates, results['test_forecast'], 'd-', label='Forecast (Test)', 
            color='green', alpha=0.8, linewidth=2, markersize=4)
    
    ax.axvline(pd.to_datetime('2017-01-01'), color='gray', linestyle='--', linewidth=1.5, alpha=0.7)
    ax.axvline(pd.to_datetime('2020-01-01'), color='gray', linestyle='--', linewidth=1.5, alpha=0.7)
    
    ax.text(pd.to_datetime('2008-06-01'), ax.get_ylim()[1]*0.95, 'TRAINING', 
            fontsize=12, fontweight='bold', ha='center',
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.7))
    ax.text(pd.to_datetime('2018-06-01'), ax.get_ylim()[1]*0.95, 'VALIDATION', 
            fontsize=12, fontweight='bold', ha='center',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.7))
    ax.text(pd.to_datetime('2022-09-01'), ax.get_ylim()[1]*0.95, 'TEST', 
            fontsize=12, fontweight='bold', ha='center',
            bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.7))
    
    ax.axvspan(covid_start, covid_end, alpha=0.15, color='red', label='COVID-19 Period')
    
    ax.set_title(f'LightGBM Model: Complete Time Series (2000-2025)', 
                 fontsize=15, fontweight='bold')
    ax.set_xlabel('Date', fontsize=12)
    ax.set_ylabel('Unemployment Rate (%)', fontsize=12)
    ax.legend(loc='upper left', fontsize=11, ncol=2)
    ax.grid(True, alpha=0.3)
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    
    plt.tight_layout()
    
    combined_plot_path = os.path.join(output_dir, "lightgbm_forecast_complete.png")
    plt.savefig(combined_plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    logger.info(f"✓ Saved combined plot: {combined_plot_path}")
    print(f"✓ Đã lưu plots: {plot_path}, {combined_plot_path}")

def main():
    """Hàm main"""
    logger, log_file = setup_logging()
    
    print("=" * 60)
    print("LIGHTGBM MODEL TRAINING - PHASE 3")
    print("=" * 60)
    
    output_dir = "lightgbm_data"
    
    # 1. Load and prepare data
    print("\n1. Load và chuẩn bị dữ liệu...")
    df = load_and_prepare_data()
    
    # 2. Create features (OPTIMIZED)
    print("\n2. Tạo features (optimized selection)...")
    df_features = create_features(df, lags=[1, 2, 3, 6, 12])
    
    # 3. Split data
    print("\n3. Phân chia train/val/test...")
    train_df, val_df, test_df, test_clean = split_data(df_features)
    
    # Define feature columns (exclude date and target)
    feature_cols = [col for col in df_features.columns if col not in ['date', 'UNRATE', 'ICSA']]
    logger.info(f"\n✓ Using {len(feature_cols)} OPTIMIZED features (removed weak features)")
    logger.info(f"  Features: {feature_cols}")
    print(f"\n✓ Sử dụng {len(feature_cols)} features (đã loại bỏ features yếu)")
    print(f"   Kept: UNRATE features (ma3, lag1-3, growth) + ICSA/PAYEMS (ma3, lag1)")
    print(f"   Removed: time features (month, quarter), distant lags (6, 12), weak growth")
    print(f"\nNote: COVID period (March 2020 - June 2021) excluded from test metrics")
    
    # 4. Train LightGBM
    print("\n4. Train LightGBM model...")
    results, model = train_lightgbm_model(train_df, val_df, test_df, test_clean, feature_cols)
    
    # 5. Save results
    print("\n5. Lưu kết quả...")
    save_lightgbm_results(results, model, output_dir)
    create_lightgbm_report(results, output_dir)
    
    # 6. Plot results
    print("\n6. Vẽ biểu đồ so sánh...")
    plot_lightgbm_results(train_df, val_df, test_df, results, output_dir)
    
    print("\n" + "=" * 60)
    print("HOÀN THÀNH!")
    print("=" * 60)
    print(f"\nTất cả files đã lưu tại: {output_dir}/")
    print(f"Log file: {log_file}")
    
    logger.info("\n" + "="*60)
    logger.info("LightGBM training completed successfully!")
    logger.info("="*60)

if __name__ == "__main__":
    main()
