"""
Script: LSTM UNRATE Only với COVID Outlier Removal
Chỉ sử dụng UNRATE, loại bỏ COVID period khỏi training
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
from sklearn.preprocessing import MinMaxScaler
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
import warnings
warnings.filterwarnings('ignore')

if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

def setup_logging():
    log_dir = "logs"
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    
    log_file = os.path.join(log_dir, f"lstm_unrate_nonoutline_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    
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
    logger.info("LSTM UNRATE Only with COVID Outlier Removal")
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
    
    test_clean = test_df[(test_df['date'] < covid_start) | (test_df['date'] > covid_end)].copy()
    
    logger.info(f"  Training: {len(train_df)} months")
    logger.info(f"  Validation: {len(val_df)} months")
    logger.info(f"  Test (full): {len(test_df)} months")
    logger.info(f"  Test (clean): {len(test_clean)} months")
    
    return train_df, val_df, test_df, test_clean

def create_sequences(data, lookback=12):
    X, y = [], []
    for i in range(lookback, len(data)):
        X.append(data[i-lookback:i, 0])
        y.append(data[i, 0])
    return np.array(X), np.array(y)

def calculate_directional_accuracy(y_true, y_pred):
    true_direction = np.sign(np.diff(y_true))
    pred_direction = np.sign(np.diff(y_pred))
    correct = (true_direction == pred_direction).sum()
    total = len(true_direction)
    if total == 0: return 0.0
    return (correct / total) * 100

def train_model(train_df, val_df, test_df, test_clean, lookback=12):
    logger = logging.getLogger(__name__)
    logger.info("\n" + "="*60)
    logger.info("Training LSTM (UNRATE Only, COVID Removal)")
    logger.info("="*60)
    
    # Prepare data
    train_data = train_df[['value']].values
    
    # Scale
    scaler = MinMaxScaler()
    train_data_scaled = scaler.fit_transform(train_data)
    
    # Create sequences
    X_train, y_train = create_sequences(train_data_scaled, lookback)
    X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
    
    logger.info(f"\nTraining: {len(X_train)} sequences, lookback={lookback}")
    
    # Build model
    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=(lookback, 1)),
        Dropout(0.2),
        LSTM(32, return_sequences=False),
        Dropout(0.2),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    
    # Train
    early_stop = EarlyStopping(monitor='loss', patience=20, restore_best_weights=True)
    model.fit(X_train, y_train, epochs=100, batch_size=16, verbose=0, callbacks=[early_stop])
    
    logger.info("✓ Model trained")
    
    # Training fitted values
    train_pred_scaled = model.predict(X_train, verbose=0)
    train_fitted = scaler.inverse_transform(train_pred_scaled).flatten()
    
    # Validation rolling forecast
    logger.info("\nValidation rolling forecast...")
    val_forecast = []
    current_data = train_data_scaled.copy()
    
    for idx in range(len(val_df)):
        if len(current_data) < lookback:
            break
        
        X_val = current_data[-lookback:].reshape(1, lookback, 1)
        pred_scaled = model.predict(X_val, verbose=0)
        pred = scaler.inverse_transform(pred_scaled)[0, 0]
        val_forecast.append(pred)
        
        # Update with actual
        actual_val = val_df.iloc[idx]['value']
        actual_scaled = scaler.transform([[actual_val]])[0, 0]
        current_data = np.vstack([current_data, [[actual_scaled]]])
        
        # Retrain periodically
        if idx % 6 == 0:
            X_new, y_new = create_sequences(current_data, lookback)
            X_new = X_new.reshape(X_new.shape[0], X_new.shape[1], 1)
            model.fit(X_new, y_new, epochs=50, batch_size=16, verbose=0)
    
    val_forecast = np.array(val_forecast)
    val_values = val_df['value'].values[:len(val_forecast)]
    
    val_mae = mean_absolute_error(val_values, val_forecast)
    val_rmse = np.sqrt(mean_squared_error(val_values, val_forecast))
    val_mape = mean_absolute_percentage_error(val_values, val_forecast) * 100
    val_da = calculate_directional_accuracy(val_values, val_forecast)
    
    logger.info(f"\nValidation Metrics:")
    logger.info(f"  MAE: {val_mae:.4f}")
    logger.info(f"  RMSE: {val_rmse:.4f}")
    logger.info(f"  MAPE: {val_mape:.2f}%")
    logger.info(f"  DA: {val_da:.2f}%")
    
    # Test rolling forecast (clean data only)
    logger.info("\nTest rolling forecast (COVID excluded)...")
    combined_df = pd.concat([train_df, val_df], ignore_index=True)
    combined_data = combined_df[['value']].values
    combined_data_scaled = scaler.fit_transform(combined_data)
    
    X_combined, y_combined = create_sequences(combined_data_scaled, lookback)
    X_combined = X_combined.reshape(X_combined.shape[0], X_combined.shape[1], 1)
    
    model_final = Sequential([
        LSTM(64, return_sequences=True, input_shape=(lookback, 1)),
        Dropout(0.2),
        LSTM(32, return_sequences=False),
        Dropout(0.2),
        Dense(1)
    ])
    model_final.compile(optimizer='adam', loss='mse', metrics=['mae'])
    model_final.fit(X_combined, y_combined, epochs=100, batch_size=16, verbose=0, callbacks=[early_stop])
    
    test_forecast_clean = []
    current_data = combined_data_scaled.copy()
    
    test_clean_reset = test_clean.reset_index(drop=True)
    
    for idx in range(len(test_clean_reset)):
        if len(current_data) < lookback:
            break
        
        X_test = current_data[-lookback:].reshape(1, lookback, 1)
        pred_scaled = model_final.predict(X_test, verbose=0)
        pred = scaler.inverse_transform(pred_scaled)[0, 0]
        test_forecast_clean.append(pred)
        
        actual_val = test_clean_reset.iloc[idx]['value']
        actual_scaled = scaler.transform([[actual_val]])[0, 0]
        current_data = np.vstack([current_data, [[actual_scaled]]])
        
        if idx % 6 == 0:
            X_new, y_new = create_sequences(current_data, lookback)
            X_new = X_new.reshape(X_new.shape[0], X_new.shape[1], 1)
            model_final.fit(X_new, y_new, epochs=50, batch_size=16, verbose=0)
    
    test_forecast_clean = np.array(test_forecast_clean)
    test_values_clean = test_clean_reset['value'].values[:len(test_forecast_clean)]
    
    test_mae = mean_absolute_error(test_values_clean, test_forecast_clean)
    test_rmse = np.sqrt(mean_squared_error(test_values_clean, test_forecast_clean))
    test_mape = mean_absolute_percentage_error(test_values_clean, test_forecast_clean) * 100
    test_da = calculate_directional_accuracy(test_values_clean, test_forecast_clean)
    
    logger.info(f"\nTest Metrics (COVID excluded):")
    logger.info(f"  MAE: {test_mae:.4f}")
    logger.info(f"  RMSE: {test_rmse:.4f}")
    logger.info(f"  MAPE: {test_mape:.2f}%")
    logger.info(f"  DA: {test_da:.2f}%")
    
    # Full test forecast (for plotting)
    test_forecast_full = []
    current_data_full = combined_data_scaled.copy()
    
    for idx in range(len(test_df)):
        if len(current_data_full) < lookback:
            break
        
        X_test = current_data_full[-lookback:].reshape(1, lookback, 1)
        pred_scaled = model_final.predict(X_test, verbose=0)
        pred = scaler.inverse_transform(pred_scaled)[0, 0]
        test_forecast_full.append(pred)
        
        actual_val = test_df.iloc[idx]['value']
        actual_scaled = scaler.transform([[actual_val]])[0, 0]
        current_data_full = np.vstack([current_data_full, [[actual_scaled]]])
        
        if idx % 6 == 0:
            X_new, y_new = create_sequences(current_data_full, lookback)
            X_new = X_new.reshape(X_new.shape[0], X_new.shape[1], 1)
            model_final.fit(X_new, y_new, epochs=50, batch_size=16, verbose=0)
    
    test_forecast_full = np.array(test_forecast_full)
    
    return {
        'model': model_final,
        'train_fitted': train_fitted,
        'val_forecast': val_forecast,
        'test_forecast_clean': test_forecast_clean,
        'test_forecast_full': test_forecast_full,
        'val_mae': val_mae, 'val_rmse': val_rmse, 'val_mape': val_mape, 'val_da': val_da,
        'test_mae': test_mae, 'test_rmse': test_rmse, 'test_mape': test_mape, 'test_da': test_da,
        'lookback': lookback
    }

def save_results(results, output_dir="lstm_unrate_nonoutline"):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    metrics = {
        'model': 'LSTM_UNRATE_NonOutline',
        'covid_removal': True,
        'val_mae': results['val_mae'], 'val_rmse': results['val_rmse'],
        'val_mape': results['val_mape'], 'val_da': results['val_da'],
        'test_mae': results['test_mae'], 'test_rmse': results['test_rmse'],
        'test_mape': results['test_mape'], 'test_da': results['test_da']
    }
    pd.DataFrame([metrics]).to_csv(os.path.join(output_dir, "metrics.csv"), index=False)
    
    pd.DataFrame({'forecast': results['val_forecast']}).to_csv(
        os.path.join(output_dir, "val_forecast.csv"), index=False)
    pd.DataFrame({'forecast': results['test_forecast_clean']}).to_csv(
        os.path.join(output_dir, "test_forecast_clean.csv"), index=False)
    pd.DataFrame({'forecast': results['test_forecast_full']}).to_csv(
        os.path.join(output_dir, "test_forecast_full.csv"), index=False)
    
    print(f"\n✓ Results saved to {output_dir}/")

def plot_results(train_df, val_df, test_df, results, output_dir="lstm_unrate_nonoutline"):
    lookback = results['lookback']
    
    # Comparison plot
    fig, axes = plt.subplots(3, 1, figsize=(15, 12))
    
    train_dates = train_df['date'].iloc[lookback:]
    axes[0].plot(train_dates, train_df['value'].iloc[lookback:], 'b-', label='True', linewidth=1.5)
    axes[0].plot(train_dates, results['train_fitted'], 'r--', label='Fitted', linewidth=1.5)
    axes[0].set_title('Training Period (2000-2016)', fontweight='bold')
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    
    axes[1].plot(val_df['date'].iloc[:len(results['val_forecast'])], 
                 val_df['value'].iloc[:len(results['val_forecast'])], 'b-', label='True', linewidth=2)
    axes[1].plot(val_df['date'].iloc[:len(results['val_forecast'])], 
                 results['val_forecast'], 'orange', linestyle='--', label='Forecast', linewidth=2)
    axes[1].set_title('Validation Period (2017-2019)', fontweight='bold')
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    axes[1].text(0.5, 0.95, f"MAE: {results['val_mae']:.3f} | MAPE: {results['val_mape']:.2f}%",
                 transform=axes[1].transAxes, ha='center', va='top',
                 bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    
    axes[2].plot(test_df['date'].iloc[:len(results['test_forecast_full'])], 
                 test_df['value'].iloc[:len(results['test_forecast_full'])], 'g-', label='True', linewidth=2)
    axes[2].plot(test_df['date'].iloc[:len(results['test_forecast_full'])], 
                 results['test_forecast_full'], 'red', linestyle='--', label='Forecast', linewidth=2)
    covid_start, covid_end = pd.Timestamp('2020-03-01'), pd.Timestamp('2021-06-30')
    axes[2].axvspan(covid_start, covid_end, alpha=0.3, color='pink', label='COVID (excluded)')
    axes[2].set_title('Test Period (2020-2025) - COVID Excluded', fontweight='bold')
    axes[2].legend()
    axes[2].grid(alpha=0.3)
    axes[2].text(0.5, 0.95, f"MAE: {results['test_mae']:.3f} | MAPE: {results['test_mape']:.2f}%",
                 transform=axes[2].transAxes, ha='center', va='top',
                 bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "lstm_forecast_comparison.png"), dpi=150)
    plt.close()
    
    # Complete plot
    fig, ax = plt.subplots(figsize=(18, 8))
    train_dates = train_df['date'].iloc[lookback:]
    ax.plot(train_dates, train_df['value'].iloc[lookback:], 'b-', label='True Values', linewidth=1.5, alpha=0.7)
    ax.plot(train_dates, results['train_fitted'], 'r--', label='Fitted', linewidth=1.5)
    ax.plot(val_df['date'].iloc[:len(results['val_forecast'])], 
            val_df['value'].iloc[:len(results['val_forecast'])], 'b-', linewidth=2)
    ax.plot(val_df['date'].iloc[:len(results['val_forecast'])], 
            results['val_forecast'], 'orange', linestyle='--', label='Forecast (Val)', linewidth=2)
    ax.plot(test_df['date'].iloc[:len(results['test_forecast_full'])], 
            test_df['value'].iloc[:len(results['test_forecast_full'])], 'b-', linewidth=2)
    ax.plot(test_df['date'].iloc[:len(results['test_forecast_full'])], 
            results['test_forecast_full'], 'green', linestyle='--', label='Forecast (Test)', linewidth=2)
    ax.axvspan(covid_start, covid_end, alpha=0.2, color='pink', label='COVID-19 (excluded)')
    ax.axvline(pd.Timestamp('2017-01-01'), color='gray', linestyle='--', alpha=0.5)
    ax.axvline(pd.Timestamp('2020-01-01'), color='gray', linestyle='--', alpha=0.5)
    ax.set_title('LSTM UNRATE NonOutline: Complete Time Series (2000-2025)', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "lstm_forecast_complete.png"), dpi=150)
    plt.close()
    
    print(f"✓ Plots saved to {output_dir}/")

def main():
    logger, log_file = setup_logging()
    output_dir = "lstm_unrate_nonoutline"
    
    print("="*60)
    print("LSTM UNRATE ONLY - COVID OUTLIER REMOVAL")
    print("="*60)
    
    df = load_data()
    train_df, val_df, test_df, test_clean = split_data_with_outlier_removal(df)
    results = train_model(train_df, val_df, test_df, test_clean, lookback=12)
    save_results(results, output_dir)
    plot_results(train_df, val_df, test_df, results, output_dir)
    
    print("\n✓ DONE!")
    print(f"Log: {log_file}")

if __name__ == "__main__":
    main()
