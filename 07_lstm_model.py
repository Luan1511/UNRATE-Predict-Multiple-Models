import sys
import io
import pandas as pd
import numpy as np
import os
from datetime import datetime
import pickle
import logging
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error
from sklearn.preprocessing import MinMaxScaler
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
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
    """Cấu hình logging"""
    log_dir = "logs"
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    
    log_file = os.path.join(log_dir, f"lstm_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    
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
    logger.info("Bắt đầu LSTM Model Training (COVID Outlier Removal)")
    logger.info("="*60)
    
    return logger, log_file

def load_and_prepare_data():
    """Load và merge dữ liệu"""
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
    
    # Aggregate ICSA to monthly
    icsa['year_month'] = icsa['date'].dt.to_period('M')
    icsa_monthly = icsa.groupby('year_month').agg({
        'value': 'mean'
    }).reset_index()
    icsa_monthly['date'] = icsa_monthly['year_month'].dt.to_timestamp()
    icsa_monthly = icsa_monthly[['date', 'value']].rename(columns={'value': 'ICSA'})
    
    # Merge
    df = unrate[['date', 'value']].rename(columns={'value': 'UNRATE'})
    df = df.merge(icsa_monthly, on='date', how='left')
    df = df.merge(payems[['date', 'value']].rename(columns={'value': 'PAYEMS'}), on='date', how='left')
    
    # Fill missing
    df = df.sort_values('date')
    df['ICSA'] = df['ICSA'].fillna(method='ffill').fillna(method='bfill')
    df['PAYEMS'] = df['PAYEMS'].fillna(method='ffill').fillna(method='bfill')
    
    logger.info(f"\nMerged data: {len(df)} months")
    logger.info(f"  Date range: {df['date'].min().date()} → {df['date'].max().date()}")
    
    return df

def split_data(df):
    """Phân chia dữ liệu với COVID Outlier Removal"""
    logger = logging.getLogger(__name__)
    logger.info("\nSplitting data...")
    
    train_end = '2016-12-31'
    val_end = '2019-12-31'
    covid_start = '2020-03-01'
    covid_end = '2021-06-30'
    
    train_df = df[df['date'] <= train_end].copy()
    val_df = df[(df['date'] > train_end) & (df['date'] <= val_end)].copy()
    test_df = df[df['date'] > val_end].copy()
    
    # Create test_clean by excluding COVID period
    test_clean = test_df[(test_df['date'] < covid_start) | (test_df['date'] > covid_end)].copy()
    
    logger.info(f"  Training: {len(train_df)} months ({train_df['date'].min().date()} → {train_df['date'].max().date()})")
    logger.info(f"  Validation: {len(val_df)} months ({val_df['date'].min().date()} → {val_df['date'].max().date()})")
    logger.info(f"  Test (full): {len(test_df)} months ({test_df['date'].min().date()} → {test_df['date'].max().date()})")
    logger.info(f"  Test (clean, COVID excluded): {len(test_clean)} months")
    
    return train_df, val_df, test_df, test_clean

def create_sequences(data, lookback=12):
    """
    Tạo sequences cho LSTM
    
    Parameters:
    -----------
    data : array, shape (n_samples, n_features)
        Time series data
    lookback : int
        Number of timesteps to look back
        
    Returns:
    --------
    X : array, shape (n_samples - lookback, lookback, n_features)
        Input sequences
    y : array, shape (n_samples - lookback,)
        Target values
    """
    X, y = [], []
    
    for i in range(lookback, len(data)):
        X.append(data[i-lookback:i])  # Sequence of past lookback steps
        y.append(data[i, 0])  # Target is UNRATE at current timestep (first feature)
    
    return np.array(X), np.array(y)

def calculate_directional_accuracy(y_true, y_pred):
    """Tính Directional Accuracy"""
    true_direction = np.sign(np.diff(y_true))
    pred_direction = np.sign(np.diff(y_pred))
    correct = (true_direction == pred_direction).sum()
    total = len(true_direction)
    da = (correct / total) * 100
    return da

def build_lstm_model(input_shape, units=50):
    """
    Build LSTM model
    
    Architecture:
    - LSTM layer 1: 50 units with return sequences
    - Dropout: 0.2
    - LSTM layer 2: 50 units
    - Dropout: 0.2
    - Dense output: 1 unit
    """
    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=input_shape),
        Dropout(0.3),
        LSTM(32, return_sequences=False),
        Dropout(0.3),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    
    return model

def train_lstm_model(train_df, val_df, test_df, test_clean, lookback=12):
    """Train LSTM model with rolling forecast (COVID Outlier Removal)"""
    logger = logging.getLogger(__name__)
    logger.info("\n" + "="*60)
    logger.info("Training LSTM Model (COVID Outlier Removal)")
    logger.info("="*60)
    
    print("\n" + "="*60)
    print("TRAINING LSTM MODEL")
    print("="*60)
    
    # Prepare data for LSTM
    feature_cols = ['UNRATE', 'ICSA', 'PAYEMS']
    
    # Extract features
    train_data = train_df[feature_cols].values
    
    # Scale data (LSTM sensitive to scale)
    scaler = MinMaxScaler()
    train_data_scaled = scaler.fit_transform(train_data)
    
    logger.info(f"\nData preparation:")
    logger.info(f"  Features: {feature_cols}")
    logger.info(f"  Lookback window: {lookback} months")
    logger.info(f"  Scaler fitted on training data")
    
    # Create sequences
    X_train, y_train = create_sequences(train_data_scaled, lookback)
    
    # Create validation sequences for monitoring (not for rolling forecast)
    val_data = val_df[feature_cols].values
    val_data_scaled = scaler.transform(val_data)
    X_val, y_val = create_sequences(val_data_scaled, lookback)
    
    logger.info(f"\nTraining sequences:")
    logger.info(f"  X_train shape: {X_train.shape}")
    logger.info(f"  y_train shape: {y_train.shape}")
    logger.info(f"  X_val shape: {X_val.shape}")
    logger.info(f"  y_val shape: {y_val.shape}")
    
    print(f"\nTraining data:")
    print(f"  Train sequences: {len(X_train)}")
    print(f"  Val sequences: {len(X_val)}")
    print(f"  Lookback: {lookback} months")
    print(f"  Features: {len(feature_cols)}")
    
    # Build model
    logger.info("\nBuilding LSTM model...")
    model = build_lstm_model(input_shape=(lookback, len(feature_cols)), units=70)
    
    # Train with validation monitoring
    logger.info("\nTraining LSTM with validation monitoring...")
    
    early_stop = EarlyStopping(monitor='loss', patience=20, restore_best_weights=True)
    
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=100,
        batch_size=32,
        verbose=0,
        callbacks=[early_stop]
    )
    
    logger.info(f"  Trained for {len(history.history['loss'])} epochs")
    logger.info(f"  Final train loss: {history.history['loss'][-1]:.6f}")
    logger.info(f"  Final val loss: {history.history['val_loss'][-1]:.6f}")
    logger.info(f"  Final train MAE: {history.history['mae'][-1]:.6f}")
    logger.info(f"  Final val MAE: {history.history['val_mae'][-1]:.6f}")
    
    print(f"\n✓ Training completed: {len(history.history['loss'])} epochs")
    print(f"  Train loss: {history.history['loss'][-1]:.4f}, Val loss: {history.history['val_loss'][-1]:.4f}")
    
    # Get training predictions (fitted values)
    train_pred_scaled = model.predict(X_train, verbose=0)
    
    # Inverse transform to original scale
    # Create dummy array for inverse transform (UNRATE is first column)
    train_pred_full = np.zeros((len(train_pred_scaled), len(feature_cols)))
    train_pred_full[:, 0] = train_pred_scaled.flatten()
    train_fitted = scaler.inverse_transform(train_pred_full)[:, 0]
    
    # Store for later use
    train_dates_fitted = train_df['date'].iloc[lookback:].values
    train_values_fitted = train_df['UNRATE'].iloc[lookback:].values
    
    # Validation with ROLLING FORECAST
    logger.info("\nForecasting validation set (rolling forecast)...")
    print("\nForecasting validation set (rolling)...")
    
    val_forecast = []
    
    # Start with training data
    current_data = train_data_scaled.copy()
    
    for idx in range(len(val_df)):
        # Get last lookback steps
        sequence = current_data[-lookback:].reshape(1, lookback, len(feature_cols))
        
        # Predict
        pred_scaled = model.predict(sequence, verbose=0)[0, 0]
        
        # Inverse transform
        pred_full = np.zeros(len(feature_cols))
        pred_full[0] = pred_scaled
        # Need to fill other features for proper inverse transform
        pred_full[1:] = val_df.iloc[idx][feature_cols[1:]].values
        pred_full_scaled = scaler.transform([pred_full])[0]
        
        # Store prediction
        pred_actual = scaler.inverse_transform([pred_full])[0, 0]
        val_forecast.append(pred_actual)
        
        # Update with actual observation
        actual_row = val_df.iloc[idx][feature_cols].values
        actual_row_scaled = scaler.transform([actual_row])[0]
        current_data = np.vstack([current_data, actual_row_scaled])
        
        # Re-train every 6 months
        if (idx + 1) % 6 == 0 and idx + 1 < len(val_df):
            X_updated, y_updated = create_sequences(current_data, lookback)
            model.fit(X_updated, y_updated, epochs=20, batch_size=16, verbose=0)
    
    val_forecast = np.array(val_forecast)
    val_values = val_df['UNRATE'].values
    
    logger.info(f"  Completed {len(val_forecast)} rolling forecasts")
    
    # Metrics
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
    
    # Re-train on train+val for test
    logger.info("\nRe-training on train+val for test forecast...")
    combined_df = pd.concat([train_df, val_df], ignore_index=True)
    combined_data = combined_df[feature_cols].values
    combined_data_scaled = scaler.fit_transform(combined_data)
    
    X_combined, y_combined = create_sequences(combined_data_scaled, lookback)
    
    model_final = build_lstm_model(input_shape=(lookback, len(feature_cols)), units=50)
    model_final.fit(X_combined, y_combined, epochs=100, batch_size=16, verbose=0, callbacks=[early_stop])
    
    # Test with ROLLING FORECAST
    logger.info("Forecasting test set (rolling forecast)...")
    print("\nForecasting test set (rolling)...")
    
    test_forecast = []
    current_data = combined_data_scaled.copy()
    
    for idx in range(len(test_df)):
        # Get last lookback steps
        sequence = current_data[-lookback:].reshape(1, lookback, len(feature_cols))
        
        # Predict
        pred_scaled = model_final.predict(sequence, verbose=0)[0, 0]
        
        # Inverse transform
        pred_full = np.zeros(len(feature_cols))
        pred_full[0] = pred_scaled
        pred_full[1:] = test_df.iloc[idx][feature_cols[1:]].values
        pred_full_scaled = scaler.transform([pred_full])[0]
        
        # Store prediction
        pred_actual = scaler.inverse_transform([pred_full])[0, 0]
        test_forecast.append(pred_actual)
        
        # Update with actual observation
        actual_row = test_df.iloc[idx][feature_cols].values
        actual_row_scaled = scaler.transform([actual_row])[0]
        current_data = np.vstack([current_data, actual_row_scaled])
        
        # Re-train every 6 months
        if (idx + 1) % 6 == 0 and idx + 1 < len(test_df):
            X_updated, y_updated = create_sequences(current_data, lookback)
            model_final.fit(X_updated, y_updated, epochs=20, batch_size=16, verbose=0)
    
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
    
    # Results
    results = {
        'model': 'LSTM',
        'lookback': lookback,
        'units': 50,
        'epochs': len(history.history['loss']),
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
        'train_dates_fitted': train_dates_fitted,
        'scaler': scaler,
        'history': history.history
    }
    
    return results, model_final

def save_lstm_results(results, model, output_dir="lstm_data"):
    """Lưu kết quả LSTM"""
    logger = logging.getLogger(__name__)
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        logger.info(f"Tạo thư mục: {output_dir}")
    
    # Save model
    model_path = os.path.join(output_dir, "lstm_model.h5")
    model.save(model_path)
    logger.info(f"\n✓ Saved model: {model_path}")
    
    # Save scaler
    scaler_path = os.path.join(output_dir, "scaler.pkl")
    with open(scaler_path, 'wb') as f:
        pickle.dump(results['scaler'], f)
    logger.info(f"✓ Saved scaler: {scaler_path}")
    
    # Save metrics
    metrics = {
        'model': results['model'],
        'lookback': results['lookback'],
        'units': results['units'],
        'epochs': results['epochs'],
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
    metrics_path = os.path.join(output_dir, "lstm_metrics.csv")
    metrics_df.to_csv(metrics_path, index=False)
    logger.info(f"✓ Saved metrics: {metrics_path}")
    
    # Save forecasts
    val_forecast_df = pd.DataFrame({'forecast': results['val_forecast']})
    val_forecast_path = os.path.join(output_dir, "val_forecast.csv")
    val_forecast_df.to_csv(val_forecast_path, index=False)
    
    test_forecast_df = pd.DataFrame({'forecast': results['test_forecast']})
    test_forecast_path = os.path.join(output_dir, "test_forecast.csv")
    test_forecast_df.to_csv(test_forecast_path, index=False)
    
    logger.info(f"✓ Saved forecasts: {val_forecast_path}, {test_forecast_path}")
    print(f"\n✓ Đã lưu model và kết quả vào {output_dir}/")

def create_lstm_report(results, output_dir="lstm_data"):
    """Tạo báo cáo LSTM"""
    logger = logging.getLogger(__name__)
    
    report = []
    report.append("="*80)
    report.append("LSTM MODEL REPORT")
    report.append("="*80)
    report.append(f"\nGenerated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    report.append("\n" + "="*80)
    report.append("MODEL SPECIFICATION")
    report.append("="*80)
    report.append("\nLSTM - Long Short-Term Memory Neural Network")
    report.append("  Deep learning approach for time series forecasting")
    report.append("  Features: UNRATE, ICSA (claims), PAYEMS (employment)")
    report.append(f"\nModel Parameters:")
    report.append(f"  Lookback window: {results['lookback']} months")
    report.append(f"  LSTM units: {results['units']}")
    report.append(f"  Training epochs: {results['epochs']}")
    report.append(f"  Architecture: 2 LSTM layers with Dropout(0.2)")
    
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
    report.append("\n• LSTM captures long-term dependencies in time series")
    report.append("• Uses sequences of past 12 months to predict next month")
    report.append("• Rolling forecast: Re-trains every 6 months with new data")
    report.append("• MinMaxScaler applied for neural network stability")
    report.append("• Test period includes COVID-19 stress test")
    
    report.append("\n" + "="*80)
    report.append("END OF REPORT")
    report.append("="*80)
    
    report_text = "\n".join(report)
    
    # Save report
    report_path = os.path.join(output_dir, "lstm_report.txt")
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report_text)
    
    logger.info(f"\n✓ Saved report: {report_path}")
    print(f"✓ Đã lưu LSTM report: {report_path}")

def plot_lstm_results(train_df, val_df, test_df, results, output_dir="lstm_data"):
    """Vẽ biểu đồ so sánh LSTM"""
    logger = logging.getLogger(__name__)
    logger.info("\nCreating LSTM comparison plots...")
    
    # Prepare data
    val_values = val_df['UNRATE'].values
    test_values = test_df['UNRATE'].values
    
    val_dates = val_df['date'].values
    test_dates = test_df['date'].values
    
    train_dates_fitted = results['train_dates_fitted']
    train_values_fitted = train_df['UNRATE'].iloc[results['lookback']:].values
    fitted_values = results['train_fitted']
    
    # Create figure with 3 subplots
    fig, axes = plt.subplots(3, 1, figsize=(16, 12))
    fig.suptitle('LSTM Model: Fitted Values vs Predictions vs True Values', 
                 fontsize=16, fontweight='bold', y=0.995)
    
    # ========== Subplot 1: Training Period ==========
    ax1 = axes[0]
    ax1.plot(train_dates_fitted, train_values_fitted, 'o-', label='True Values', 
             color='blue', alpha=0.7, linewidth=2, markersize=3)
    ax1.plot(train_dates_fitted, fitted_values, 's-', label='Fitted Values (LSTM)', 
             color='red', alpha=0.7, linewidth=1.5, markersize=2)
    
    ax1.set_title(f'Training Period: Fitted vs True (2001-2016, Lookback={results["lookback"]})', 
                  fontsize=13, fontweight='bold')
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
    
    plot_path = os.path.join(output_dir, "lstm_forecast_comparison.png")
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    logger.info(f"✓ Saved plot: {plot_path}")
    
    # ========== Combined plot ==========
    fig2, ax = plt.subplots(figsize=(18, 8))
    
    all_dates = np.concatenate([train_dates_fitted, val_dates, test_dates])
    all_values = np.concatenate([train_values_fitted, val_values, test_values])
    ax.plot(all_dates, all_values, 'o-', label='True Values', 
            color='blue', alpha=0.6, linewidth=2, markersize=2)
    
    ax.plot(train_dates_fitted, fitted_values, 's-', label='Fitted (Training)', 
            color='red', alpha=0.6, linewidth=1.5, markersize=2)
    
    ax.plot(val_dates, results['val_forecast'], '^-', label='Forecast (Validation)', 
            color='orange', alpha=0.8, linewidth=2, markersize=4)
    
    ax.plot(test_dates, results['test_forecast'], 'd-', label='Forecast (Test)', 
            color='green', alpha=0.8, linewidth=2, markersize=4)
    
    ax.axvline(pd.to_datetime('2017-01-01'), color='gray', linestyle='--', linewidth=1.5, alpha=0.7)
    ax.axvline(pd.to_datetime('2020-01-01'), color='gray', linestyle='--', linewidth=1.5, alpha=0.7)
    
    ax.text(pd.to_datetime('2009-01-01'), ax.get_ylim()[1]*0.95, 'TRAINING', 
            fontsize=12, fontweight='bold', ha='center',
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.7))
    ax.text(pd.to_datetime('2018-06-01'), ax.get_ylim()[1]*0.95, 'VALIDATION', 
            fontsize=12, fontweight='bold', ha='center',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.7))
    ax.text(pd.to_datetime('2022-09-01'), ax.get_ylim()[1]*0.95, 'TEST', 
            fontsize=12, fontweight='bold', ha='center',
            bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.7))
    
    ax.axvspan(covid_start, covid_end, alpha=0.15, color='red', label='COVID-19 Period')
    
    ax.set_title(f'LSTM Model: Complete Time Series (2001-2025)', 
                 fontsize=15, fontweight='bold')
    ax.set_xlabel('Date', fontsize=12)
    ax.set_ylabel('Unemployment Rate (%)', fontsize=12)
    ax.legend(loc='upper left', fontsize=11, ncol=2)
    ax.grid(True, alpha=0.3)
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    
    plt.tight_layout()
    
    combined_plot_path = os.path.join(output_dir, "lstm_forecast_complete.png")
    plt.savefig(combined_plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    logger.info(f"✓ Saved combined plot: {combined_plot_path}")
    print(f"✓ Đã lưu plots: {plot_path}, {combined_plot_path}")

def plot_training_history(history_dict, output_dir="lstm_data"):
    """Vẽ biểu đồ training history (loss và MAE)"""
    logger = logging.getLogger(__name__)
    logger.info("\nCreating training history plots...")
    
    # Create figure with 2 subplots
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # ========== Subplot 1: Loss ==========
    ax1 = axes[0]
    epochs = range(1, len(history_dict['loss']) + 1)
    
    ax1.plot(epochs, history_dict['loss'], 'b-', label='Training Loss', linewidth=2, marker='o', markersize=3, alpha=0.7)
    ax1.plot(epochs, history_dict['val_loss'], 'r-', label='Validation Loss', linewidth=2, marker='s', markersize=3, alpha=0.7)
    
    # Mark best epoch
    best_epoch = np.argmin(history_dict['val_loss']) + 1
    best_val_loss = np.min(history_dict['val_loss'])
    ax1.axvline(best_epoch, color='green', linestyle='--', linewidth=1.5, alpha=0.5, label=f'Best Epoch: {best_epoch}')
    ax1.plot(best_epoch, best_val_loss, 'g*', markersize=15, label=f'Best Val Loss: {best_val_loss:.6f}')
    
    ax1.set_title('Training vs Validation Loss', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss (MSE)', fontsize=12)
    ax1.legend(loc='upper right', fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # ========== Subplot 2: MAE ==========
    ax2 = axes[1]
    
    ax2.plot(epochs, history_dict['mae'], 'b-', label='Training MAE', linewidth=2, marker='o', markersize=3, alpha=0.7)
    ax2.plot(epochs, history_dict['val_mae'], 'r-', label='Validation MAE', linewidth=2, marker='s', markersize=3, alpha=0.7)
    
    # Mark best epoch
    best_epoch_mae = np.argmin(history_dict['val_mae']) + 1
    best_val_mae = np.min(history_dict['val_mae'])
    ax2.axvline(best_epoch_mae, color='green', linestyle='--', linewidth=1.5, alpha=0.5, label=f'Best Epoch: {best_epoch_mae}')
    ax2.plot(best_epoch_mae, best_val_mae, 'g*', markersize=15, label=f'Best Val MAE: {best_val_mae:.6f}')
    
    ax2.set_title('Training vs Validation MAE', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('MAE', fontsize=12)
    ax2.legend(loc='upper right', fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    plt.suptitle('LSTM Training History', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    history_plot_path = os.path.join(output_dir, "lstm_training_history.png")
    plt.savefig(history_plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    logger.info(f"✓ Saved training history plot: {history_plot_path}")
    print(f"✓ Đã lưu training history plot: {history_plot_path}")
    
    # Print summary
    print(f"\nTraining Summary:")
    print(f"  Total epochs: {len(history_dict['loss'])}")
    print(f"  Best val loss epoch: {best_epoch} (val_loss: {best_val_loss:.6f})")
    print(f"  Best val MAE epoch: {best_epoch_mae} (val_mae: {best_val_mae:.6f})")
    print(f"  Final train loss: {history_dict['loss'][-1]:.6f}")
    print(f"  Final val loss: {history_dict['val_loss'][-1]:.6f}")
    print(f"  Final train MAE: {history_dict['mae'][-1]:.6f}")
    print(f"  Final val MAE: {history_dict['val_mae'][-1]:.6f}")

def main():
    logger, log_file = setup_logging()
    
    print("=" * 60)
    print("LSTM MODEL TRAINING - PHASE 3")
    print("=" * 60)
    
    output_dir = "lstm_data"
    
    # 1. Load data
    print("\n1. Load và chuẩn bị dữ liệu...")
    df = load_and_prepare_data()
    
    # 2. Split data
    print("\n2. Phân chia train/val/test...")
    train_df, val_df, test_df, test_clean = split_data(df)
    
    print(f"Note: COVID period (March 2020 - June 2021) excluded from test metrics")
    
    # 3. Train LSTM
    print("\n3. Train LSTM model...")
    results, model = train_lstm_model(train_df, val_df, test_df, test_clean, lookback=12)
    
    # 4. Save results
    print("\n4. Lưu kết quả...")
    save_lstm_results(results, model, output_dir)
    create_lstm_report(results, output_dir)
    
    # 5. Plot training history
    print("\n5. Vẽ biểu đồ training history...")
    plot_training_history(results['history'], output_dir)
    
    # 6. Plot results
    print("\n6. Vẽ biểu đồ so sánh...")
    plot_lstm_results(train_df, val_df, test_df, results, output_dir)
    
    print("\n" + "=" * 60)
    print("HOÀN THÀNH!")
    print("=" * 60)
    print(f"\nTất cả files đã lưu tại: {output_dir}/")
    print(f"Log file: {log_file}")
    
    logger.info("\n" + "="*60)
    logger.info("LSTM training completed successfully!")
    logger.info("="*60)

if __name__ == "__main__":
    main()
