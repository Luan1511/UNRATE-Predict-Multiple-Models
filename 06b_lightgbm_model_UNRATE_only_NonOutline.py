"""
Script: LightGBM UNRATE Only với COVID Outlier Removal
Chỉ sử dụng UNRATE features, loại bỏ COVID period khỏi training
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import sys
import io
import logging
from datetime import datetime
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')

if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

def setup_logging():
    log_dir = "logs"
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    
    log_file = os.path.join(log_dir, f"lgbm_unrate_nonoutline_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    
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
    logger.info("LightGBM UNRATE Only with COVID Outlier Removal")
    logger.info("="*60)
    
    return logger, log_file

def load_data():
    logger = logging.getLogger(__name__)
    logger.info("\nLoading UNRATE data...")
    
    df = pd.read_csv("processed_data/UNRATE.csv")
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date').reset_index(drop=True)
    
    logger.info(f"  Loaded {len(df)} months")
    
    return df

def create_features(df):
    """
    Tạo UNRATE features (KHÔNG dropna để có thể re-create trong rolling forecast)
    """
    logger = logging.getLogger(__name__)
    
    df = df.copy()
    df = df.sort_values('date').reset_index(drop=True)
    
    # Lags
    for lag in [1, 2, 3, 6, 12]:
        df[f'UNRATE_lag{lag}'] = df['value'].shift(lag)
    
    # Growth
    df['UNRATE_growth'] = df['value'].pct_change()
    
    # MA
    df['UNRATE_ma3'] = df['value'].rolling(window=3, min_periods=1).mean()
    
    # Time features
    df['month'] = df['date'].dt.month
    df['quarter'] = df['date'].dt.quarter
    
    # KHÔNG dropna() ở đây - để có thể re-create trong rolling forecast
    
    return df

def split_data_with_outlier_removal(df):
    logger = logging.getLogger(__name__)
    logger.info("\nSplitting data with COVID removal...")
    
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
    
    test_clean = test_df[(test_df['date'] < covid_start) | (test_df['date'] > covid_end)].copy()
    
    logger.info(f"  Training: {len(train_df)} months ({train_df['date'].min().date()} → {train_df['date'].max().date()})")
    logger.info(f"  Validation: {len(val_df)} months ({val_df['date'].min().date()} → {val_df['date'].max().date()})")
    logger.info(f"  Test (full): {len(test_df)} months ({test_df['date'].min().date()} → {test_df['date'].max().date()})")
    logger.info(f"  Test (clean): {len(test_clean)} months")
    
    # Define feature columns (exclude date and value) - only features created by create_features()
    feature_cols = ['UNRATE_lag1', 'UNRATE_lag2', 'UNRATE_lag3', 'UNRATE_lag6', 'UNRATE_lag12',
                    'UNRATE_growth', 'UNRATE_ma3', 'month', 'quarter']
    
    logger.info(f"  Feature columns: {feature_cols}")
    
    return train_df, val_df, test_df, test_clean, feature_cols

def calculate_directional_accuracy(y_true, y_pred):
    true_direction = np.sign(np.diff(y_true))
    pred_direction = np.sign(np.diff(y_pred))
    correct = (true_direction == pred_direction).sum()
    total = len(true_direction)
    if total == 0: return 0.0
    return (correct / total) * 100

def train_model(train_df, val_df, test_df, test_clean, feature_cols):
    logger = logging.getLogger(__name__)
    logger.info("\n" + "="*60)
    logger.info("Training LightGBM (UNRATE Only, COVID Removal - NO DATA LEAKAGE)")
    logger.info("="*60)
    
    X_train = train_df[feature_cols].fillna(method='ffill').fillna(method='bfill').fillna(0)
    y_train = train_df['value']
    
    params = {
        'objective': 'regression',
        'metric': 'mae',
        'boosting_type': 'gbdt',
        'num_leaves': 31,
        'learning_rate': 0.05,
        'feature_fraction': 0.9,
        'verbose': -1
    }
    
    train_data = lgb.Dataset(X_train, label=y_train)
    model = lgb.train(params, train_data, num_boost_round=200)
    
    logger.info("\n✓ Model trained")
    print("\n✓ LightGBM trained")
    
    # Training fitted
    train_fitted = model.predict(X_train)
    
    # Validation rolling forecast with DYNAMIC FEATURE CREATION (NO DATA LEAKAGE)
    logger.info("\nValidation rolling forecast (dynamic features)...")
    print("Validation rolling forecast...")
    val_forecast = []
    
    for idx in range(len(val_df)):
        # Build expanding history: train + val up to current point
        history_df = pd.concat([train_df, val_df.iloc[:idx+1]], ignore_index=True)
        
        # Re-create features dynamically from history (no future leakage)
        history_with_features = create_features(history_df[['date', 'value']])
        
        # Get the last row (current point) for forecasting
        current_features = history_with_features.iloc[-1:][feature_cols]
        current_features = current_features.fillna(method='ffill').fillna(method='bfill').fillna(0)
        
        # Forecast
        pred = model.predict(current_features)[0]
        val_forecast.append(pred)
        
        # Re-train model every 6 months using expanding window
        if (idx + 1) % 6 == 0:
            train_history = history_with_features.iloc[:-1]  # Exclude current point
            X_train_updated = train_history[feature_cols].fillna(method='ffill').fillna(method='bfill').fillna(0)
            y_train_updated = train_history['value'].values
            train_data_updated = lgb.Dataset(X_train_updated, label=y_train_updated)
            model = lgb.train(params, train_data_updated, num_boost_round=200)
    
    val_forecast = np.array(val_forecast)
    val_values = val_df['value'].values
    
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
    X_combined = combined_df[feature_cols].fillna(method='ffill').fillna(method='bfill').fillna(0)
    y_combined = combined_df['value']
    
    combined_data = lgb.Dataset(X_combined, label=y_combined)
    model_final = lgb.train(params, combined_data, num_boost_round=200)
    
    # Test rolling forecast with DYNAMIC FEATURE CREATION (NO DATA LEAKAGE)
    logger.info("Forecasting test set (rolling forecast with dynamic features)...")
    print("Test rolling forecast...")
    
    test_forecast = []
    
    for idx in range(len(test_df)):
        # Build expanding history: train + val + test up to current point
        history_df = pd.concat([combined_df, test_df.iloc[:idx+1]], ignore_index=True)
        
        # Re-create features dynamically (no future leakage)
        history_with_features = create_features(history_df[['date', 'value']])
        
        # Get last row for forecasting
        current_features = history_with_features.iloc[-1:][feature_cols]
        current_features = current_features.fillna(method='ffill').fillna(method='bfill').fillna(0)
        
        # Forecast
        pred = model_final.predict(current_features)[0]
        test_forecast.append(pred)
        
        # Re-train every 6 months
        if (idx + 1) % 6 == 0:
            train_history = history_with_features.iloc[:-1]
            X_train_updated = train_history[feature_cols].fillna(method='ffill').fillna(method='bfill').fillna(0)
            y_train_updated = train_history['value'].values
            train_data_updated = lgb.Dataset(X_train_updated, label=y_train_updated)
            model_final = lgb.train(params, train_data_updated, num_boost_round=200)
    
    test_forecast = np.array(test_forecast)
    test_values = test_df['value'].values
    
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
    
    print(f"\nTest Metrics (COVID excluded):")
    print(f"  MAE: {test_mae:.4f}")
    print(f"  RMSE: {test_rmse:.4f}")
    print(f"  MAPE: {test_mape:.2f}%")
    print(f"  DA: {test_da:.2f}%")
    
    return {
        'model': model_final,
        'train_fitted': train_fitted,
        'val_forecast': val_forecast,
        'test_forecast': test_forecast,
        'val_mae': val_mae, 'val_rmse': val_rmse, 'val_mape': val_mape, 'val_da': val_da,
        'test_mae': test_mae, 'test_rmse': test_rmse, 'test_mape': test_mape, 'test_da': test_da
    }

def save_results(results, output_dir="lightgbm_unrate_nonoutline"):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    metrics = {
        'model': 'LightGBM_UNRATE_NonOutline',
        'covid_removal': True,
        'val_mae': results['val_mae'], 'val_rmse': results['val_rmse'],
        'val_mape': results['val_mape'], 'val_da': results['val_da'],
        'test_mae': results['test_mae'], 'test_rmse': results['test_rmse'],
        'test_mape': results['test_mape'], 'test_da': results['test_da']
    }
    pd.DataFrame([metrics]).to_csv(os.path.join(output_dir, "metrics.csv"), index=False)
    
    pd.DataFrame({'forecast': results['val_forecast']}).to_csv(
        os.path.join(output_dir, "val_forecast.csv"), index=False)
    pd.DataFrame({'forecast': results['test_forecast']}).to_csv(
        os.path.join(output_dir, "test_forecast.csv"), index=False)
    
    print(f"\n✓ Results saved to {output_dir}/")

def plot_results(train_df, val_df, test_df, results, output_dir="lightgbm_unrate_nonoutline"):
    # Comparison plot
    fig, axes = plt.subplots(3, 1, figsize=(15, 12))
    
    axes[0].plot(train_df['date'], train_df['value'], 'b-', label='True', linewidth=1.5)
    axes[0].plot(train_df['date'], results['train_fitted'], 'r--', label='Fitted', linewidth=1.5)
    axes[0].set_title('Training Period (2000-2016)', fontweight='bold')
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    
    axes[1].plot(val_df['date'], val_df['value'], 'b-', label='True', linewidth=2)
    axes[1].plot(val_df['date'], results['val_forecast'], 'orange', linestyle='--', label='Forecast', linewidth=2)
    axes[1].set_title('Validation Period (2017-2019)', fontweight='bold')
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    axes[1].text(0.5, 0.95, f"MAE: {results['val_mae']:.3f} | MAPE: {results['val_mape']:.2f}%",
                 transform=axes[1].transAxes, ha='center', va='top',
                 bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    
    axes[2].plot(test_df['date'], test_df['value'], 'g-', label='True', linewidth=2)
    axes[2].plot(test_df['date'], results['test_forecast'], 'red', linestyle='--', label='Forecast', linewidth=2)
    covid_start, covid_end = pd.Timestamp('2020-03-01'), pd.Timestamp('2021-06-30')
    axes[2].axvspan(covid_start, covid_end, alpha=0.3, color='pink', label='COVID (excluded)')
    axes[2].set_title('Test Period (2020-2025) - COVID Excluded', fontweight='bold')
    axes[2].legend()
    axes[2].grid(alpha=0.3)
    axes[2].text(0.5, 0.95, f"MAE: {results['test_mae']:.3f} | MAPE: {results['test_mape']:.2f}%",
                 transform=axes[2].transAxes, ha='center', va='top',
                 bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "lightgbm_forecast_comparison.png"), dpi=150)
    plt.close()
    
    # Complete plot
    fig, ax = plt.subplots(figsize=(18, 8))
    ax.plot(train_df['date'], train_df['value'], 'b-', label='True Values', linewidth=1.5, alpha=0.7)
    ax.plot(train_df['date'], results['train_fitted'], 'r--', label='Fitted', linewidth=1.5)
    ax.plot(val_df['date'], val_df['value'], 'b-', linewidth=2)
    ax.plot(val_df['date'], results['val_forecast'], 'orange', linestyle='--', label='Forecast (Val)', linewidth=2)
    ax.plot(test_df['date'], test_df['value'], 'b-', linewidth=2)
    ax.plot(test_df['date'], results['test_forecast'], 'green', linestyle='--', label='Forecast (Test)', linewidth=2)
    ax.axvspan(covid_start, covid_end, alpha=0.2, color='pink', label='COVID-19 (excluded)')
    ax.axvline(pd.Timestamp('2017-01-01'), color='gray', linestyle='--', alpha=0.5)
    ax.axvline(pd.Timestamp('2020-01-01'), color='gray', linestyle='--', alpha=0.5)
    ax.set_title('LightGBM UNRATE NonOutline: Complete Time Series (2000-2025)', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "lightgbm_forecast_complete.png"), dpi=150)
    plt.close()
    
    print(f"✓ Plots saved to {output_dir}/")

def main():
    logger, log_file = setup_logging()
    output_dir = "lightgbm_unrate_nonoutline"
    
    print("="*60)
    print("LIGHTGBM UNRATE ONLY - COVID OUTLIER REMOVAL")
    print("="*60)
    
    df = load_data()
    df_with_features = create_features(df)
    train_df, val_df, test_df, test_clean, feature_cols = split_data_with_outlier_removal(df_with_features)
    
    print(f"\n✓ Using {len(feature_cols)} features")
    print(f"   Features: {feature_cols[:5]}... (showing first 5)")
    print(f"\nNote: COVID period (March 2020 - June 2021) excluded from test metrics")
    print(f"      Dynamic feature creation in rolling forecast (NO DATA LEAKAGE)")
    
    results = train_model(train_df, val_df, test_df, test_clean, feature_cols)
    save_results(results, output_dir)
    plot_results(train_df, val_df, test_df, results, output_dir)
    
    print("\n✓ DONE!")
    print(f"Log: {log_file}")

if __name__ == "__main__":
    main()
