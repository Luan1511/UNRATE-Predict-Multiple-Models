"""
Script: Buffer GM(1,1) với COVID Outlier Removal
Loại bỏ COVID period (Mar 2020 - Jun 2021) khỏi training
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error
import logging
import sys
import io
import os
from datetime import datetime
from tqdm import tqdm

if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

def setup_logging():
    log_dir = "logs"
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    
    log_file = os.path.join(log_dir, f"gm11_nonoutline_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

def calculate_directional_accuracy(y_true, y_pred):
    true_direction = np.sign(np.diff(y_true))
    pred_direction = np.sign(np.diff(y_pred))
    correct = (true_direction == pred_direction).sum()
    total = len(true_direction)
    if total == 0: return 0.0
    return (correct / total) * 100

class BufferGM11:
    def __init__(self, alpha=0.7):
        self.alpha = alpha
        self.a = None
        self.b = None
        self.X0 = None
        self.weights = None
    
    def _calculate_weights(self, n):
        k = np.arange(n)
        weights = self.alpha ** (n - 1 - k)
        return weights / weights.sum()
    
    def fit(self, X):
        X = np.array(X).flatten()
        n = len(X)
        
        self.weights = self._calculate_weights(n)
        X_buffer = np.sum(self.weights * X)
        
        X0_seq = np.full(n, X_buffer)
        X1 = np.cumsum(X0_seq)
        
        Z = -0.5 * (X1[:-1] + X1[1:])
        Y = X0_seq[1:]
        
        B = np.column_stack([Z, np.ones(len(Z))])
        params = np.linalg.lstsq(B, Y, rcond=None)[0]
        
        self.a = params[0]
        self.b = params[1]
        self.X0 = X0_seq
    
    def predict(self, n_ahead=1):
        n = len(self.X0)
        k = np.arange(n, n + n_ahead)
        
        # Handle edge case when a is very small or zero
        if abs(self.a) < 1e-10:
            # Use linear extrapolation
            return self.X0[-1] + self.b
        
        X1_pred = (self.X0[0] - self.b / self.a) * np.exp(-self.a * k) + self.b / self.a
        X0_pred = X1_pred[0] - (self.X0[0] - self.b / self.a) * np.exp(-self.a * (n - 1))
        
        return X0_pred

def load_data():
    logger = logging.getLogger(__name__)
    logger.info("\nLoading UNRATE data...")
    
    df = pd.read_csv("processed_data/UNRATE.csv")
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date').reset_index(drop=True)
    
    df['value_ma6'] = df['value'].rolling(window=6, min_periods=1).mean()
    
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

def rolling_forecast_buffer(train_df, val_df, test_df, test_clean, alpha=0.7, window=48):
    logger = logging.getLogger(__name__)
    logger.info(f"\nBuffer GM(1,1): alpha={alpha}, window={window}")
    
    # Validation
    val_forecast = []
    history = train_df['value_ma6'].values.copy()
    
    for idx in range(len(val_df)):
        hist = history[-window:] if window and len(history) > window else history
        
        model = BufferGM11(alpha=alpha)
        model.fit(hist)
        pred = model.predict(n_ahead=1)
        val_forecast.append(pred)
        
        actual = val_df.iloc[idx]['value_ma6']
        history = np.append(history, actual)
    
    val_forecast = np.array(val_forecast)
    val_values = val_df['value'].values
    
    val_mae = mean_absolute_error(val_values, val_forecast)
    val_rmse = np.sqrt(mean_squared_error(val_values, val_forecast))
    val_mape = mean_absolute_percentage_error(val_values, val_forecast) * 100
    val_da = calculate_directional_accuracy(val_values, val_forecast)
    
    logger.info(f"\nValidation Metrics (COVID excluded from training):")
    logger.info(f"  MAE: {val_mae:.4f}")
    logger.info(f"  RMSE: {val_rmse:.4f}")
    logger.info(f"  MAPE: {val_mape:.2f}%")
    logger.info(f"  DA: {val_da:.2f}%")
    
    # Test on clean data
    test_forecast_clean = []
    history = np.concatenate([train_df['value_ma6'].values, val_df['value_ma6'].values])
    
    for idx in range(len(test_clean)):
        hist = history[-window:] if window and len(history) > window else history
        
        model = BufferGM11(alpha=alpha)
        model.fit(hist)
        pred = model.predict(n_ahead=1)
        test_forecast_clean.append(pred)
        
        actual = test_clean.iloc[idx]['value_ma6']
        history = np.append(history, actual)
    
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
    
    # Full test forecast
    test_forecast_full = []
    history_full = np.concatenate([train_df['value_ma6'].values, val_df['value_ma6'].values])
    
    for idx in range(len(test_df)):
        hist = history_full[-window:] if window and len(history_full) > window else history_full
        
        model = BufferGM11(alpha=alpha)
        model.fit(hist)
        pred = model.predict(n_ahead=1)
        test_forecast_full.append(pred)
        
        actual = test_df.iloc[idx]['value_ma6']
        history_full = np.append(history_full, actual)
    
    test_forecast_full = np.array(test_forecast_full)
    
    # Training fitted
    train_fitted = []
    for i in range(len(train_df)):
        hist = train_df['value_ma6'].values[:i+1]
        hist = hist[-window:] if window and len(hist) > window else hist
        
        if len(hist) < 4:
            train_fitted.append(train_df.iloc[i]['value'])
            continue
        
        model = BufferGM11(alpha=alpha)
        model.fit(hist)
        pred = model.predict(n_ahead=1)
        train_fitted.append(pred)
    
    train_fitted = np.array(train_fitted)
    
    return {
        'train_fitted': train_fitted,
        'val_forecast': val_forecast,
        'test_forecast_clean': test_forecast_clean,
        'test_forecast_full': test_forecast_full,
        'val_mae': val_mae, 'val_rmse': val_rmse, 'val_mape': val_mape, 'val_da': val_da,
        'test_mae': test_mae, 'test_rmse': test_rmse, 'test_mape': test_mape, 'test_da': test_da
    }

def save_results(results, output_dir="gm11_nonoutline"):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    metrics = {
        'model': 'BufferGM11_NonOutline',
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

def plot_results(train_df, val_df, test_df, results, output_dir="gm11_nonoutline"):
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
    axes[2].plot(test_df['date'], results['test_forecast_full'], 'red', linestyle='--', label='Forecast', linewidth=2)
    covid_start, covid_end = pd.Timestamp('2020-03-01'), pd.Timestamp('2021-06-30')
    axes[2].axvspan(covid_start, covid_end, alpha=0.3, color='pink', label='COVID (excluded)')
    axes[2].set_title('Test Period (2020-2025) - COVID Excluded', fontweight='bold')
    axes[2].legend()
    axes[2].grid(alpha=0.3)
    axes[2].text(0.5, 0.95, f"MAE: {results['test_mae']:.3f} | MAPE: {results['test_mape']:.2f}%",
                 transform=axes[2].transAxes, ha='center', va='top',
                 bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "gm11_forecast_comparison.png"), dpi=150)
    plt.close()
    
    # Complete plot
    fig, ax = plt.subplots(figsize=(18, 8))
    ax.plot(train_df['date'], train_df['value'], 'b-', label='True Values', linewidth=1.5, alpha=0.7)
    ax.plot(train_df['date'], results['train_fitted'], 'r--', label='Fitted', linewidth=1.5)
    ax.plot(val_df['date'], val_df['value'], 'b-', linewidth=2)
    ax.plot(val_df['date'], results['val_forecast'], 'orange', linestyle='--', label='Forecast (Val)', linewidth=2)
    ax.plot(test_df['date'], test_df['value'], 'b-', linewidth=2)
    ax.plot(test_df['date'], results['test_forecast_full'], 'green', linestyle='--', label='Forecast (Test)', linewidth=2)
    ax.axvspan(covid_start, covid_end, alpha=0.2, color='pink', label='COVID-19 (excluded)')
    ax.axvline(pd.Timestamp('2017-01-01'), color='gray', linestyle='--', alpha=0.5)
    ax.axvline(pd.Timestamp('2020-01-01'), color='gray', linestyle='--', alpha=0.5)
    ax.set_title('Buffer GM(1,1) NonOutline: Complete Time Series (2000-2025)', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "gm11_forecast_complete.png"), dpi=150)
    plt.close()
    
    print(f"✓ Plots saved to {output_dir}/")

def main():
    logger = setup_logging()
    output_dir = "gm11_nonoutline"
    
    print("="*60)
    print("BUFFER GM(1,1) - COVID OUTLIER REMOVAL")
    print("="*60)
    
    df = load_data()
    train_df, val_df, test_df, test_clean = split_data_with_outlier_removal(df)
    results = rolling_forecast_buffer(train_df, val_df, test_df, test_clean, alpha=0.7, window=48)
    save_results(results, output_dir)
    plot_results(train_df, val_df, test_df, results, output_dir)
    
    print("\n✓ DONE!")

if __name__ == "__main__":
    main()
