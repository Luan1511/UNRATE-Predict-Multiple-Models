"""
Script thiết lập Baseline và chia dữ liệu
Thực hiện theo PHASE 2: Data Splitting & Baseline Setup
"""
import sys
import io
import pandas as pd
import numpy as np
import os
from datetime import datetime
import pickle
import logging
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error
from pmdarima import auto_arima
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import warnings
warnings.filterwarnings('ignore')

if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

def setup_logging():
    """Cấu hình logging"""
    log_dir = "logs"
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    
    log_file = os.path.join(log_dir, f"baseline_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    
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
    logger.info("Bắt đầu Baseline Setup")
    logger.info("="*60)
    
    return logger, log_file

def load_data(data_dir="processed_data"):
    """
    Load dữ liệu UNRATE đã xử lý
    """
    logger = logging.getLogger(__name__)
    
    file_path = os.path.join(data_dir, "UNRATE.csv")
    df = pd.read_csv(file_path)
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date')
    
    logger.info(f"Load UNRATE: {len(df)} dòng")
    logger.info(f"Date range: {df['date'].min().date()} → {df['date'].max().date()}")
    
    return df

def split_data(df):
    """
    Phân chia dữ liệu theo thời gian
    - Training: 2000-01 to 2016-12
    - Validation: 2017-01 to 2019-12  
    - Test: 2020-01 to 2025-12
    """
    logger = logging.getLogger(__name__)
    logger.info("\nPhân chia dữ liệu...")
    
    # Define split dates
    train_end = '2016-12-31'
    val_end = '2019-12-31'
    
    # Split
    train_df = df[df['date'] <= train_end].copy()
    val_df = df[(df['date'] > train_end) & (df['date'] <= val_end)].copy()
    test_df = df[df['date'] > val_end].copy()
    
    logger.info(f"\nTraining set: {len(train_df)} months ({train_df['date'].min().date()} → {train_df['date'].max().date()})")
    logger.info(f"Validation set: {len(val_df)} months ({val_df['date'].min().date()} → {val_df['date'].max().date()})")
    logger.info(f"Test set: {len(test_df)} months ({test_df['date'].min().date()} → {test_df['date'].max().date()})")
    
    print(f"\n✓ Training: {len(train_df)} months (2000-2016)")
    print(f"✓ Validation: {len(val_df)} months (2017-2019)")
    print(f"✓ Test: {len(test_df)} months (2020-2025)")
    
    return train_df, val_df, test_df

def save_splits(train_df, val_df, test_df, output_dir="baseline_data"):
    """
    Lưu các splits thành CSV
    """
    logger = logging.getLogger(__name__)
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        logger.info(f"Tạo thư mục: {output_dir}")
    
    # Save
    train_path = os.path.join(output_dir, "train.csv")
    val_path = os.path.join(output_dir, "val.csv")
    test_path = os.path.join(output_dir, "test.csv")
    
    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)
    
    logger.info(f"\n✓ Saved: {train_path}")
    logger.info(f"✓ Saved: {val_path}")
    logger.info(f"✓ Saved: {test_path}")
    
    print(f"\n✓ Đã lưu train/val/test splits vào {output_dir}/")

def fit_scaler(train_df, method='standard'):
    """
    Fit scaler trên training set
    """
    logger = logging.getLogger(__name__)
    logger.info(f"\nFitting {method} scaler trên training set...")
    
    if method == 'standard':
        scaler = StandardScaler()
    elif method == 'minmax':
        scaler = MinMaxScaler()
    else:
        raise ValueError(f"Unknown method: {method}")

    train_values = train_df['value'].values.reshape(-1, 1)
    scaler.fit(train_values)
    
    logger.info(f"✓ Scaler fitted on {len(train_values)} training samples")
    
    if method == 'standard':
        logger.info(f"  Mean: {scaler.mean_[0]:.4f}")
        logger.info(f"  Std: {scaler.scale_[0]:.4f}")
    elif method == 'minmax':
        logger.info(f"  Min: {scaler.data_min_[0]:.4f}")
        logger.info(f"  Max: {scaler.data_max_[0]:.4f}")
    
    return scaler

def save_scaler(scaler, output_dir="baseline_data"):
    """
    Lưu scaler thành pickle file
    """
    logger = logging.getLogger(__name__)
    
    scaler_path = os.path.join(output_dir, "scaler.pkl")
    with open(scaler_path, 'wb') as f:
        pickle.dump(scaler, f)
    
    logger.info(f"✓ Saved scaler: {scaler_path}")
    print(f"✓ Đã lưu scaler: {scaler_path}")

def calculate_directional_accuracy(y_true, y_pred):
    """
    Tính Directional Accuracy: % dự báo đúng hướng tăng/giảm
    """
    # Tính direction: 1 nếu tăng, -1 nếu giảm, 0 nếu không đổi
    true_direction = np.sign(np.diff(y_true))
    pred_direction = np.sign(np.diff(y_pred))
    
    # So sánh
    correct = (true_direction == pred_direction).sum()
    total = len(true_direction)
    
    da = (correct / total) * 100
    return da

def train_arima_baseline(train_df, val_df, test_df):
    """
    Train ARIMA baseline model
    """
    logger = logging.getLogger(__name__)
    logger.info("\n" + "="*60)
    logger.info("Training ARIMA Baseline")
    logger.info("="*60)
    
    print("\n" + "="*60)
    print("TRAINING ARIMA BASELINE")
    print("="*60)
    
    # Prepare data
    train_values = train_df['value'].values
    val_values = val_df['value'].values
    test_values = test_df['value'].values
    
    # Auto ARIMA to find optimal (p,d,q)
    logger.info("\nSearching for optimal ARIMA(p,d,q)...")
    print("\nĐang tìm kiếm optimal ARIMA(p,d,q)...")
    
    model = auto_arima(
        train_values,
        start_p=0, max_p=5,
        start_q=0, max_q=5,
        d=None,
        seasonal=False,
        trace=False,
        error_action='ignore',
        suppress_warnings=True,
        stepwise=True,
        information_criterion='aic'
    )
    
    order = model.order
    logger.info(f"\n✓ Optimal ARIMA order: {order}")
    logger.info(f"  AIC: {model.aic():.2f}")
    logger.info(f"  BIC: {model.bic():.2f}")
    
    print(f"\n✓ Optimal ARIMA{order}")
    print(f"  AIC: {model.aic():.2f}")
    print(f"  BIC: {model.bic():.2f}")
    
    # IMPORTANT: Save fitted values from training model BEFORE re-fitting
    train_fitted = model.predict_in_sample()
    logger.info(f"\nSaved {len(train_fitted)} fitted values from training model")
    
    # Forecast on validation set with ROLLING FORECAST
    logger.info("\nForecasting validation set (rolling forecast)...")
    n_val = len(val_values)
    val_forecast = []
    
    # Rolling forecast: predict 1-step ahead, then update with actual value
    for i in range(n_val):
        # Forecast next step
        forecast = model.predict(n_periods=1)[0]
        val_forecast.append(forecast)
        
        # Update model with actual observation
        model.update(val_values[i:i+1])
    
    val_forecast = np.array(val_forecast)
    logger.info(f"  Completed {len(val_forecast)} rolling forecasts")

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
    
    # Re-fit on train+val for test forecast
    logger.info("\nRe-fitting on train+val for test forecast...")
    combined_values = np.concatenate([train_values, val_values])
    
    model_final = auto_arima(
        combined_values,
        start_p=order[0], max_p=order[0],
        start_q=order[2], max_q=order[2],
        d=order[1],
        seasonal=False,
        trace=False,
        error_action='ignore',
        suppress_warnings=True
    )
    
    # Forecast on test set with ROLLING FORECAST
    logger.info("Forecasting test set (rolling forecast)...")
    n_test = len(test_values)
    test_forecast = []
    
    # Rolling forecast: predict 1-step ahead, then update with actual value
    for i in range(n_test):
        # Forecast next step
        forecast = model_final.predict(n_periods=1)[0]
        test_forecast.append(forecast)
        
        # Update model with actual observation
        model_final.update(test_values[i:i+1])
    
    test_forecast = np.array(test_forecast)
    logger.info(f"  Completed {len(test_forecast)} rolling forecasts")

    test_mae = mean_absolute_error(test_values, test_forecast)
    test_rmse = np.sqrt(mean_squared_error(test_values, test_forecast))
    test_mape = mean_absolute_percentage_error(test_values, test_forecast) * 100
    test_da = calculate_directional_accuracy(test_values, test_forecast)
    
    logger.info(f"\nTest Metrics:")
    logger.info(f"  MAE: {test_mae:.4f}")
    logger.info(f"  RMSE: {test_rmse:.4f}")
    logger.info(f"  MAPE: {test_mape:.2f}%")
    logger.info(f"  DA: {test_da:.2f}%")
    
    print(f"\nTest Metrics:")
    print(f"  MAE: {test_mae:.4f}")
    print(f"  RMSE: {test_rmse:.4f}")
    print(f"  MAPE: {test_mape:.2f}%")
    print(f"  DA: {test_da:.2f}%")

    results = {
        'model': 'ARIMA',
        'order': order,
        'aic': model.aic(),
        'bic': model.bic(),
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
        'train_fitted': train_fitted
    }
    
    return results, model_final

def save_baseline_results(results, model, output_dir="baseline_data"):
    """
    Lưu kết quả baseline
    """
    logger = logging.getLogger(__name__)

    model_path = os.path.join(output_dir, "arima_model.pkl")
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    logger.info(f"\n✓ Saved model: {model_path}")

    metrics = {
        'model': results['model'],
        'order': str(results['order']),
        'aic': results['aic'],
        'bic': results['bic'],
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
    metrics_path = os.path.join(output_dir, "baseline_metrics.csv")
    metrics_df.to_csv(metrics_path, index=False)
    logger.info(f"✓ Saved metrics: {metrics_path}")

    val_forecast_df = pd.DataFrame({
        'forecast': results['val_forecast']
    })
    val_forecast_path = os.path.join(output_dir, "val_forecast.csv")
    val_forecast_df.to_csv(val_forecast_path, index=False)
    
    test_forecast_df = pd.DataFrame({
        'forecast': results['test_forecast']
    })
    test_forecast_path = os.path.join(output_dir, "test_forecast.csv")
    test_forecast_df.to_csv(test_forecast_path, index=False)
    
    logger.info(f"✓ Saved forecasts: {val_forecast_path}, {test_forecast_path}")
    
    print(f"\n✓ Đã lưu model và kết quả vào {output_dir}/")

def plot_baseline_results(train_df, val_df, test_df, results, model, output_dir="baseline_data"):
    """
    Vẽ biểu đồ so sánh fitted values, dự đoán và giá trị thực
    """
    logger = logging.getLogger(__name__)
    logger.info("\nCreating baseline comparison plots...")

    train_values = train_df['value'].values
    val_values = val_df['value'].values
    test_values = test_df['value'].values
    
    train_dates = train_df['date'].values
    val_dates = val_df['date'].values
    test_dates = test_df['date'].values

    fitted_values = results['train_fitted']

    d_order = results['order'][1]
    
    if len(fitted_values) < len(train_values):
        logger.info(f"Fitted values: {len(fitted_values)}, Training data: {len(train_values)}, Offset: {d_order}")
        train_dates_aligned = train_dates[d_order:d_order+len(fitted_values)]
        train_values_aligned = train_values[d_order:d_order+len(fitted_values)]
    else:
        logger.warning(f"Fitted values length ({len(fitted_values)}) >= training data length ({len(train_values)})")
        fitted_values = fitted_values[-len(train_values):]
        train_dates_aligned = train_dates
        train_values_aligned = train_values

    fig, axes = plt.subplots(3, 1, figsize=(16, 12))
    fig.suptitle('ARIMA Baseline: Fitted Values vs Predictions vs True Values', 
                 fontsize=16, fontweight='bold', y=0.995)
    
    # ========== Subplot 1: Training Period (Fitted Values) ==========
    ax1 = axes[0]
    ax1.plot(train_dates, train_values, 'o-', label='True Values', 
             color='blue', alpha=0.7, linewidth=2, markersize=3)
    ax1.plot(train_dates_aligned, fitted_values, 's-', label='Fitted Values (In-Sample)', 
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
    
    # Highlight COVID-19 period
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

    plot_path = os.path.join(output_dir, "baseline_forecast_comparison.png")
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    logger.info(f"✓ Saved plot: {plot_path}")
    print(f"✓ Đã lưu plot: {plot_path}")
    
    # ========== Create combined plot (all periods) ==========
    fig2, ax = plt.subplots(figsize=(18, 8))

    all_dates = np.concatenate([train_dates, val_dates, test_dates])
    all_values = np.concatenate([train_values, val_values, test_values])
    ax.plot(all_dates, all_values, 'o-', label='True Values', 
            color='blue', alpha=0.6, linewidth=2, markersize=2)

    ax.plot(train_dates_aligned, fitted_values, 's-', label='Fitted (Training)', 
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
    
    # Highlight COVID-19 period
    covid_start = pd.to_datetime('2020-03-01')
    covid_end = pd.to_datetime('2021-12-31')
    ax.axvspan(covid_start, covid_end, alpha=0.15, color='red', label='COVID-19 Period')

    ax.set_title(f'ARIMA{results["order"]} Baseline: Complete Time Series (2000-2025)', 
                 fontsize=15, fontweight='bold')
    ax.set_xlabel('Date', fontsize=12)
    ax.set_ylabel('Unemployment Rate (%)', fontsize=12)
    ax.legend(loc='upper left', fontsize=11, ncol=2)
    ax.grid(True, alpha=0.3)
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    
    plt.tight_layout()

    combined_plot_path = os.path.join(output_dir, "baseline_forecast_complete.png")
    plt.savefig(combined_plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    logger.info(f"✓ Saved combined plot: {combined_plot_path}")
    print(f"✓ Đã lưu combined plot: {combined_plot_path}")

def create_baseline_report(results, output_dir="baseline_data"):
    """
    Tạo báo cáo baseline
    """
    logger = logging.getLogger(__name__)
    
    report = []
    report.append("="*80)
    report.append("ARIMA BASELINE REPORT")
    report.append("="*80)
    report.append(f"\nGenerated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    report.append("\n" + "="*80)
    report.append("MODEL SPECIFICATION")
    report.append("="*80)
    report.append(f"\nModel: ARIMA{results['order']}")
    report.append(f"  p (AR order): {results['order'][0]}")
    report.append(f"  d (Differencing): {results['order'][1]}")
    report.append(f"  q (MA order): {results['order'][2]}")
    report.append(f"\nInformation Criteria:")
    report.append(f"  AIC: {results['aic']:.2f}")
    report.append(f"  BIC: {results['bic']:.2f}")
    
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
    report.append("\n• This ARIMA model serves as the baseline for comparison")
    report.append("• Test period (2020-2025) includes COVID-19 shock")
    report.append("• Higher test errors expected due to unprecedented volatility")
    report.append("• Directional Accuracy indicates trend prediction capability")
    report.append("• Multivariate models (LightGBM, LSTM) should outperform this baseline")
    
    report.append("\n" + "="*80)
    report.append("END OF REPORT")
    report.append("="*80)
    
    report_text = "\n".join(report)
    
    # Save report
    report_path = os.path.join(output_dir, "baseline_report.txt")
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report_text)
    
    logger.info(f"\n✓ Saved report: {report_path}")
    print(f"✓ Đã lưu baseline report: {report_path}")

def main():
    """
    Hàm main
    """
    # Setup
    logger, log_file = setup_logging()
    
    print("=" * 60)
    print("BASELINE SETUP - PHASE 2")
    print("=" * 60)
    
    output_dir = "baseline_data"
    
    # 1. Load data
    print("\n1. Load dữ liệu...")
    df = load_data("processed_data")
    
    # 2. Split data
    print("\n2. Phân chia train/val/test...")
    train_df, val_df, test_df = split_data(df)
    save_splits(train_df, val_df, test_df, output_dir)
    
    # 3. Fit scaler
    print("\n3. Fit scaler trên training set...")
    scaler = fit_scaler(train_df, method='standard')
    save_scaler(scaler, output_dir)
    
    # 4. Train ARIMA baseline
    print("\n4. Train ARIMA baseline...")
    results, model = train_arima_baseline(train_df, val_df, test_df)
    
    # 5. Save results
    print("\n5. Lưu kết quả...")
    save_baseline_results(results, model, output_dir)
    create_baseline_report(results, output_dir)
    
    # 6. Plot results
    print("\n6. Vẽ biểu đồ so sánh...")
    plot_baseline_results(train_df, val_df, test_df, results, model, output_dir)
    
    print("\n" + "=" * 60)
    print("HOÀN THÀNH!")
    print("=" * 60)
    print(f"\nTất cả files đã lưu tại: {output_dir}/")
    print(f"Log file: {log_file}")
    
    logger.info("\n" + "="*60)
    logger.info("Baseline setup completed successfully!")
    logger.info("="*60)

if __name__ == "__main__":
    main()
