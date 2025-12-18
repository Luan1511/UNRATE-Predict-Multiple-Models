"""
Script: ARIMA Baseline với COVID Outlier Removal
Loại bỏ COVID period (Mar 2020 - Jun 2021) khỏi training data
"""
import sys
import io
import pandas as pd
import numpy as np
import os
from datetime import datetime
import logging
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error
from pmdarima import auto_arima
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

def setup_logging():
    log_dir = "logs"
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    
    log_file = os.path.join(log_dir, f"arima_nonoutline_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    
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
    logger.info("ARIMA with COVID Outlier Removal")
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
    
    # COVID outlier period
    covid_start = '2020-03-01'
    covid_end = '2021-06-30'
    
    train_df = df[df['date'] <= train_end].copy()
    val_df = df[(df['date'] > train_end) & (df['date'] <= val_end)].copy()
    test_df = df[df['date'] > val_end].copy()
    
    # Remove COVID from test data for training purposes
    test_clean = test_df[(test_df['date'] < covid_start) | (test_df['date'] > covid_end)].copy()
    test_covid = test_df[(test_df['date'] >= covid_start) & (test_df['date'] <= covid_end)].copy()
    
    logger.info(f"\n  Training: {len(train_df)} months")
    logger.info(f"  Validation: {len(val_df)} months")
    logger.info(f"  Test (full): {len(test_df)} months")
    logger.info(f"  Test (clean): {len(test_clean)} months")
    logger.info(f"  COVID period removed: {len(test_covid)} months")
    
    return train_df, val_df, test_df, test_clean, test_covid

def calculate_directional_accuracy(y_true, y_pred):
    true_direction = np.sign(np.diff(y_true))
    pred_direction = np.sign(np.diff(y_pred))
    correct = (true_direction == pred_direction).sum()
    total = len(true_direction)
    if total == 0: return 0.0
    return (correct / total) * 100

def train_arima(train_df, val_df, test_df, test_clean):
    logger = logging.getLogger(__name__)
    logger.info("\n" + "="*60)
    logger.info("Training ARIMA (COVID Outlier Removed)")
    logger.info("="*60)
    
    # Auto ARIMA
    logger.info("\nSearching optimal ARIMA(p,d,q)...")
    
    train_values = train_df['value'].values
    
    model = auto_arima(
        train_values,
        start_p=0, start_q=0,
        max_p=5, max_q=5,
        d=None,
        seasonal=False,
        stepwise=True,
        suppress_warnings=True,
        error_action='ignore',
        trace=True
    )
    
    best_order = model.order
    logger.info(f"\n✓ Best Order: ARIMA{best_order}")
    print(f"\n✓ Best ARIMA Order: {best_order}")
    
    # Validation rolling forecast
    logger.info("\nValidation rolling forecast...")
    val_forecast = []
    history = list(train_values)
    
    for actual in val_df['value'].values:
        model_fit = auto_arima(
            history,
            start_p=best_order[0], start_q=best_order[2],
            max_p=best_order[0], max_q=best_order[2],
            d=best_order[1],
            seasonal=False,
            suppress_warnings=True,
            error_action='ignore'
        )
        pred = model_fit.predict(n_periods=1)[0]
        val_forecast.append(pred)
        history.append(actual)
    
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
    
    # Test rolling forecast (on clean data only)
    logger.info("\nTest rolling forecast (COVID excluded from training)...")
    test_forecast_clean = []
    history = list(train_values) + list(val_values)
    
    for actual in test_clean['value'].values:
        model_fit = auto_arima(
            history,
            start_p=best_order[0], start_q=best_order[2],
            max_p=best_order[0], max_q=best_order[2],
            d=best_order[1],
            seasonal=False,
            suppress_warnings=True,
            error_action='ignore'
        )
        pred = model_fit.predict(n_periods=1)[0]
        test_forecast_clean.append(pred)
        history.append(actual)
    
    test_forecast_clean = np.array(test_forecast_clean)
    test_values_clean = test_clean['value'].values
    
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
    history_full = list(train_values) + list(val_values)
    
    for actual in test_df['value'].values:
        model_fit = auto_arima(
            history_full,
            start_p=best_order[0], start_q=best_order[2],
            max_p=best_order[0], max_q=best_order[2],
            d=best_order[1],
            seasonal=False,
            suppress_warnings=True,
            error_action='ignore'
        )
        pred = model_fit.predict(n_periods=1)[0]
        test_forecast_full.append(pred)
        history_full.append(actual)
    
    test_forecast_full = np.array(test_forecast_full)
    
    return {
        'best_order': best_order,
        'val_forecast': val_forecast,
        'test_forecast_clean': test_forecast_clean,
        'test_forecast_full': test_forecast_full,
        'val_mae': val_mae, 'val_rmse': val_rmse, 'val_mape': val_mape, 'val_da': val_da,
        'test_mae': test_mae, 'test_rmse': test_rmse, 'test_mape': test_mape, 'test_da': test_da
    }

def save_results(results, output_dir="arima_nonoutline"):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    metrics = {
        'model': 'ARIMA_NonOutline',
        'order': str(results['best_order']),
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

def plot_results(train_df, val_df, test_df, test_clean, results, output_dir="arima_nonoutline"):
    # Comparison plot
    fig, axes = plt.subplots(3, 1, figsize=(15, 12))
    
    axes[0].plot(train_df['date'], train_df['value'], 'b-', label='True', linewidth=1.5)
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
    axes[2].plot(test_df['date'], results['test_forecast_full'], 'red', linestyle='--', label='Forecast', linewidth=2)
    covid_start, covid_end = pd.Timestamp('2020-03-01'), pd.Timestamp('2021-06-30')
    axes[2].axvspan(covid_start, covid_end, alpha=0.3, color='pink', label='COVID (excluded from train)')
    axes[2].set_title('Test Period (2020-2025) - COVID Excluded from Training', fontweight='bold')
    axes[2].legend()
    axes[2].grid(alpha=0.3)
    axes[2].text(0.5, 0.95, f"MAE: {results['test_mae']:.3f} | MAPE: {results['test_mape']:.2f}%",
                 transform=axes[2].transAxes, ha='center', va='top',
                 bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "arima_forecast_comparison.png"), dpi=150)
    plt.close()
    
    # Complete plot
    fig, ax = plt.subplots(figsize=(18, 8))
    ax.plot(train_df['date'], train_df['value'], 'b-', label='True Values', linewidth=1.5, alpha=0.7)
    ax.plot(val_df['date'], val_df['value'], 'b-', linewidth=2)
    ax.plot(val_df['date'], results['val_forecast'], 'orange', linestyle='--', label='Forecast (Val)', linewidth=2)
    ax.plot(test_df['date'], test_df['value'], 'b-', linewidth=2)
    ax.plot(test_df['date'], results['test_forecast_full'], 'green', linestyle='--', label='Forecast (Test)', linewidth=2)
    ax.axvspan(covid_start, covid_end, alpha=0.2, color='pink', label='COVID-19 (excluded)')
    ax.axvline(pd.Timestamp('2017-01-01'), color='gray', linestyle='--', alpha=0.5)
    ax.axvline(pd.Timestamp('2020-01-01'), color='gray', linestyle='--', alpha=0.5)
    ax.set_title('ARIMA NonOutline: Complete Time Series (2000-2025)', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "arima_forecast_complete.png"), dpi=150)
    plt.close()
    
    print(f"✓ Plots saved to {output_dir}/")

def main():
    logger, log_file = setup_logging()
    output_dir = "arima_nonoutline"
    
    print("="*60)
    print("ARIMA - COVID OUTLIER REMOVAL")
    print("="*60)
    
    df = load_data()
    train_df, val_df, test_df, test_clean, test_covid = split_data_with_outlier_removal(df)
    results = train_arima(train_df, val_df, test_df, test_clean)
    save_results(results, output_dir)
    plot_results(train_df, val_df, test_df, test_clean, results, output_dir)
    
    print("\n✓ DONE!")
    print(f"Log: {log_file}")

if __name__ == "__main__":
    main()
