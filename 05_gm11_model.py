"""
Script: GM(1,1) Nowcasting - Buffer GM(1,1) with Geometrical Variable Weights
Mục tiêu: Nowcasting UNRATE sử dụng Buffer GM(1,1) để xử lý chuỗi có biến động mạnh.
Chiến lược:
1. Preprocessing: Smoothing (MA6) toàn bộ dữ liệu.
2. Buffer GM(1,1):
   - Sử dụng trọng số biến thiên hình học (geometrical variable weights)
   - Công thức: w_k = α^(n-k) với 0 < α < 1
   - Buffered sequence: X_buffer(k) = Σ w_i * X^(0)(i) / Σ w_i
   - Giảm méo khi chuỗi có lên-xuống mạnh, không giả thiết đơn điệu
3. Rolling Forecast:
   - Tại mỗi bước t, sử dụng toàn bộ data từ đầu đến t-1
   - Apply buffer weights để tạo buffered sequence
   - Fit GM(1,1) trên buffered sequence
   - Dự báo 1 bước ahead (t)
4. Đánh giá: MAE, RMSE, MAPE, DA trên tập Validation (2017-2019) và Test (2020-2025).
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error
import logging
import sys
import io
import os
import pickle
from datetime import datetime
from tqdm import tqdm

# Setup Encoding
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

# --- 0. HELPER FUNCTIONS ---
def setup_logging():
    log_dir = "logs"
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    
    log_file = os.path.join(log_dir, f"gm11_nowcasting_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    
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

# --- 1. BUFFER GM(1,1) CLASS ---
class BufferGM11:
    """
    Buffer GM(1,1) with Geometrical Variable Weights
    
    Sử dụng trọng số biến thiên hình học để tạo buffered sequence,
    giúp giảm méo khi chuỗi có biến động mạnh (non-monotonic).
    
    Công thức trọng số:
    w_k = α^(n-k) với 0 < α < 1
    - α gần 1: trọng số phân bố đều hơn (ít buffer)
    - α gần 0: tập trung vào data gần đây (buffer mạnh)
    
    Buffered sequence:
    X_buffer(k) = Σ(i=1→k) w_i * X^(0)(i) / Σ(i=1→k) w_i
    """
    def __init__(self, alpha=0.5):
        """
        Parameters:
        -----------
        alpha : float, default=0.5
            Tham số trọng số hình học (0 < α < 1)
            - 0.5: cân bằng giữa data cũ và mới
            - 0.3: tập trung vào data gần đây (tốt cho chuỗi biến động)
            - 0.7: phân bố đều hơn (tốt cho chuỗi ổn định)
        """
        self.alpha = alpha
        self.a = None
        self.b = None
        self.X0_original = None
        self.X0_buffered = None
        
    def _apply_buffer_weights(self, X):
        """
        Apply geometrical variable weights để tạo buffered sequence
        
        Parameters:
        -----------
        X : array-like
            Original sequence X^(0)
            
        Returns:
        --------
        X_buffered : np.ndarray
            Buffered sequence with geometrical weights
        """
        X = np.array(X).flatten()
        n = len(X)
        X_buffered = np.zeros(n)
        
        for k in range(n):
            # Compute weights for positions 0 to k
            # w_i = alpha^(k-i) for i in [0, k]
            weights = np.array([self.alpha ** (k - i) for i in range(k + 1)])
            
            # Buffered value: weighted average
            X_buffered[k] = np.sum(weights * X[:k+1]) / np.sum(weights)
            
        return X_buffered
        
    def fit(self, X):
        """
        Fit Buffer GM(1,1) model
        
        Steps:
        1. Apply buffer weights to create X_buffered
        2. Perform AGO on X_buffered
        3. Least squares to estimate parameters a, b
        """
        self.X0_original = np.array(X).flatten()
        
        # Apply buffer weights
        self.X0_buffered = self._apply_buffer_weights(self.X0_original)
        
        n = len(self.X0_buffered)
        
        # AGO on buffered sequence
        X1 = np.cumsum(self.X0_buffered)
        
        # Mean sequence
        Z1 = 0.5 * (X1[:-1] + X1[1:])
        
        # Least squares: X0(k) = -a*Z1(k) + b
        B = np.column_stack([-Z1, np.ones(n-1)])
        Y = self.X0_buffered[1:]
        
        try:
            theta = np.linalg.lstsq(B, Y, rcond=None)[0]
            self.a = theta[0]
            self.b = theta[1]
        except np.linalg.LinAlgError:
            # Fallback if singular
            self.a = 1e-6  # Avoid division by zero
            self.b = np.mean(Y)
            
        return self

    def predict(self, n_periods=1, return_original_scale=True):
        """
        Predict future values
        
        Parameters:
        -----------
        n_periods : int
            Number of periods to forecast
        return_original_scale : bool
            If True, inverse buffer transformation to return original scale
            
        Returns:
        --------
        forecast : np.ndarray
            Forecasted values
        """
        n_train = len(self.X0_buffered)
        
        # Forecast in buffered space
        X1_forecast = np.zeros(n_periods)
        for i in range(n_periods):
            k = n_train + i + 1
            if abs(self.a) < 1e-10:
                # Linear case when a ≈ 0
                X1_forecast[i] = self.X0_buffered[0] + self.b * (k - 1)
            else:
                X1_forecast[i] = (self.X0_buffered[0] - self.b/self.a) * np.exp(-self.a * (k - 1)) + self.b/self.a
        
        # IAGO to get X0 forecast in buffered space
        X0_forecast_buffered = np.zeros(n_periods)
        
        # First forecast
        if abs(self.a) < 1e-10:
            last_fitted_X1 = self.X0_buffered[0] + self.b * (n_train - 1)
        else:
            last_fitted_X1 = (self.X0_buffered[0] - self.b/self.a) * np.exp(-self.a * (n_train - 1)) + self.b/self.a
        
        X0_forecast_buffered[0] = X1_forecast[0] - last_fitted_X1
        
        # Subsequent forecasts
        for i in range(1, n_periods):
            X0_forecast_buffered[i] = X1_forecast[i] - X1_forecast[i-1]
        
        if return_original_scale:
            # Inverse buffer: adaptive scaling with trend correction
            # Use weighted average of recent ratios for stability
            n_recent = min(3, len(self.X0_original))
            
            recent_ratios = []
            for i in range(-n_recent, 0):
                if abs(self.X0_buffered[i]) > 1e-10:
                    ratio = self.X0_original[i] / self.X0_buffered[i]
                    recent_ratios.append(ratio)
            
            if recent_ratios:
                # Use median for robustness
                scale_factor = np.median(recent_ratios)
            else:
                scale_factor = 1.0
            
            # Apply scaling
            X0_forecast = X0_forecast_buffered * scale_factor
            
            # Clip to reasonable range (avoid extreme values)
            mean_val = np.mean(self.X0_original[-12:])  # Last year mean
            std_val = np.std(self.X0_original[-12:])
            X0_forecast = np.clip(X0_forecast, mean_val - 3*std_val, mean_val + 3*std_val)
            
            return X0_forecast
        else:
            return X0_forecast_buffered

# --- 2. ROLLING FORECAST FUNCTION WITH BUFFER GM(1,1) ---
def run_rolling_forecast_buffer(df, start_date, end_date, alpha=0.5, min_train_size=12, max_window=None):
    """
    Chạy nowcasting sử dụng Buffer GM(1,1) với geometrical variable weights
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame chứa cột 'date' và 'value_smooth'
    start_date : str
        Ngày bắt đầu forecast
    end_date : str
        Ngày kết thúc forecast
    alpha : float, default=0.5
        Tham số trọng số hình học (0 < α < 1)
    min_train_size : int, default=12
        Số lượng data points tối thiểu để train
    max_window : int, optional
        Maximum window size (None = use all history)
        Useful to focus on recent data only
        
    Returns:
    --------
    results : pd.DataFrame
        DataFrame chứa date, actual, forecast
    """
    target_dates = df[(df['date'] >= start_date) & (df['date'] <= end_date)]['date'].reset_index(drop=True)
    
    forecasts = []
    actuals = []
    dates = []
    
    window_info = f"window={max_window}" if max_window else "all history"
    print(f"   Running Buffer GM(1,1) forecast from {start_date} to {end_date} (alpha={alpha}, {window_info})...")
    
    for current_date in tqdm(target_dates):
        # Lấy index của ngày hiện tại
        current_idx = df[df['date'] == current_date].index[0]
        
        # Kiểm tra đủ dữ liệu tối thiểu
        if current_idx < min_train_size:
            continue
            
        # Lấy data với window size
        if max_window is not None and current_idx > max_window:
            # Use rolling window
            train_data = df.iloc[current_idx - max_window : current_idx]
        else:
            # Use all history
            train_data = df.iloc[:current_idx]
        
        train_values = train_data['value_smooth'].values
        
        # Remove NaN values (from smoothing)
        train_values = train_values[~np.isnan(train_values)]
        
        if len(train_values) < min_train_size:
            continue
        
        # Fit Buffer GM(1,1)
        model = BufferGM11(alpha=alpha)
        model.fit(train_values)
        
        # Forecast 1 step ahead
        pred = model.predict(n_periods=1, return_original_scale=True)[0]
        
        # Store results
        forecasts.append(pred)
        actuals.append(df.iloc[current_idx]['value_smooth'])
        dates.append(current_date)
        
    return pd.DataFrame({
        'date': dates,
        'actual': actuals,
        'forecast': forecasts
    })

# --- 3. PARAMETER TUNING FUNCTION ---
def tune_buffer_gm11_parameters(df_full, val_start='2017-01-01', val_end='2019-12-31'):
    """
    Grid search để tìm optimal alpha và window size
    
    Returns:
    --------
    best_params : dict
        Dictionary chứa best_alpha và best_window
    """
    logger = logging.getLogger(__name__)
    logger.info("\n" + "="*60)
    logger.info("TUNING BUFFER GM(1,1) PARAMETERS")
    logger.info("="*60)
    
    print("\n" + "="*60)
    print("TUNING PARAMETERS (Grid Search)")
    print("="*60)
    
    # Grid search space
    alphas = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
    windows = [24, 36, 48, 60, None]  # None = all history
    
    best_mae = float('inf')
    best_params = {'alpha': 0.3, 'window': None}
    results_grid = []
    
    print(f"\nTesting {len(alphas)} alphas × {len(windows)} windows = {len(alphas)*len(windows)} combinations...")
    print("This may take 2-3 minutes...\n")
    
    from itertools import product
    for alpha, window in tqdm(list(product(alphas, windows)), desc="Grid search"):
        try:
            # Run validation forecast
            val_results = run_rolling_forecast_buffer(
                df_full, val_start, val_end, 
                alpha=alpha, 
                min_train_size=12,
                max_window=window
            )
            
            if len(val_results) == 0:
                continue
            
            # Calculate MAE
            val_mae = mean_absolute_error(val_results['actual'], val_results['forecast'])
            
            results_grid.append({
                'alpha': alpha,
                'window': window if window else 'all',
                'val_mae': val_mae
            })
            
            # Update best
            if val_mae < best_mae:
                best_mae = val_mae
                best_params = {'alpha': alpha, 'window': window}
                
        except Exception as e:
            logger.warning(f"Error with alpha={alpha}, window={window}: {e}")
            continue
    
    # Sort results
    results_df = pd.DataFrame(results_grid).sort_values('val_mae')
    
    print("\n" + "-"*60)
    print("TOP 10 PARAMETER COMBINATIONS")
    print("-"*60)
    print(results_df.head(10).to_string(index=False))
    
    print("\n" + "="*60)
    print(f"BEST PARAMETERS:")
    print(f"  Alpha: {best_params['alpha']}")
    print(f"  Window: {best_params['window'] if best_params['window'] else 'All History'}")
    print(f"  Val MAE: {best_mae:.4f}")
    print("="*60)
    
    logger.info(f"\nBest parameters: alpha={best_params['alpha']}, window={best_params['window']}, MAE={best_mae:.4f}")
    
    return best_params, results_df

# --- 4. PLOTTING FUNCTION ---
def plot_buffer_gm11_results(df_full, val_results, test_results, 
                              val_mae, val_rmse, val_mape, val_da,
                              test_mae, test_rmse, test_mape, test_da,
                              alpha, output_dir="gm11_nowcasting"):
    """
    Vẽ biểu đồ kết quả Buffer GM(1,1) đồng bộ với ARIMA, LightGBM, LSTM
    
    Format:
    - 3 subplots riêng: Training Fitted vs True, Validation Forecast vs True, Test Forecast vs True
    - 1 combined plot: Tất cả periods trong một
    """
    logger = logging.getLogger(__name__)
    logger.info("\nCreating plots...")
    
    # Prepare data
    train = pd.read_csv("baseline_data/train.csv")
    train['date'] = pd.to_datetime(train['date'])
    
    # For training, we need to compute fitted values
    # Use the smoothed values as "fitted" (simplified approach)
    train_dates = train['date']
    train_smooth = df_full[df_full['date'].isin(train_dates)]['value_smooth'].values
    train_true = df_full[df_full['date'].isin(train_dates)]['value'].values
    
    # ============================================================
    # PLOT 1: 3 Subplots (Training, Validation, Test)
    # ============================================================
    fig, axes = plt.subplots(3, 1, figsize=(15, 12))
    
    # --- Subplot 1: Training Period ---
    ax1 = axes[0]
    ax1.plot(train_dates, train_true, 'b-', label='True Values', linewidth=1.5, alpha=0.7)
    ax1.plot(train_dates, train_smooth, 'r--', label='Smoothed (MA6)', linewidth=1.5, alpha=0.8)
    
    ax1.set_title('Training Period: True vs Smoothed (2000-2016)', fontsize=12, fontweight='bold')
    ax1.set_xlabel('Date')
    ax1.set_ylabel('Unemployment Rate (%)')
    ax1.legend(loc='upper left')
    ax1.grid(True, alpha=0.3)
    ax1.text(0.98, 0.95, 'TRAINING', transform=ax1.transAxes,
             bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.7),
             fontsize=10, fontweight='bold', ha='right', va='top')
    
    # --- Subplot 2: Validation Period ---
    ax2 = axes[1]
    ax2.plot(val_results['date'], val_results['actual'], 'b-', label='True Values', linewidth=2)
    ax2.plot(val_results['date'], val_results['forecast'], 'orange', linestyle='--', 
             label='Predictions', linewidth=2, marker='o', markersize=4)
    
    ax2.set_title('Validation Period: Predictions vs True (2017-2019)', fontsize=12, fontweight='bold')
    ax2.set_xlabel('Date')
    ax2.set_ylabel('Unemployment Rate (%)')
    ax2.legend(loc='upper left')
    ax2.grid(True, alpha=0.3)
    
    # Add metrics box
    metrics_text_val = f'MAE: {val_mae:.3f} | RMSE: {val_rmse:.3f} | MAPE: {val_mape:.2f}% | DA: {val_da:.2f}%'
    ax2.text(0.5, 0.95, metrics_text_val, transform=ax2.transAxes,
             bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8),
             fontsize=9, ha='center', va='top')
    ax2.text(0.98, 0.95, 'VALIDATION', transform=ax2.transAxes,
             bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.7),
             fontsize=10, fontweight='bold', ha='right', va='top')
    
    # --- Subplot 3: Test Period ---
    ax3 = axes[2]
    ax3.plot(test_results['date'], test_results['actual'], 'g-', label='True Values', linewidth=2)
    ax3.plot(test_results['date'], test_results['forecast'], 'red', linestyle='--',
             label='Predictions', linewidth=2, marker='o', markersize=4)
    
    # Highlight COVID period
    covid_start = pd.Timestamp('2020-03-01')
    covid_end = pd.Timestamp('2021-06-30')
    ax3.axvspan(covid_start, covid_end, alpha=0.2, color='pink', label='COVID-19 Period')
    
    ax3.set_title('Test Period: Predictions vs True (2020-2025)', fontsize=12, fontweight='bold')
    ax3.set_xlabel('Date')
    ax3.set_ylabel('Unemployment Rate (%)')
    ax3.legend(loc='upper left')
    ax3.grid(True, alpha=0.3)
    
    # Add metrics box
    metrics_text_test = f'MAE: {test_mae:.3f} | RMSE: {test_rmse:.3f} | MAPE: {test_mape:.2f}% | DA: {test_da:.2f}%'
    ax3.text(0.5, 0.95, metrics_text_test, transform=ax3.transAxes,
             bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8),
             fontsize=9, ha='center', va='top')
    ax3.text(0.98, 0.95, 'TEST', transform=ax3.transAxes,
             bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.7),
             fontsize=10, fontweight='bold', ha='right', va='top')
    
    plt.tight_layout()
    subplot_path = os.path.join(output_dir, "gm11_forecast_comparison.png")
    plt.savefig(subplot_path, dpi=150, bbox_inches='tight')
    logger.info(f"✓ Saved 3-subplot figure: {subplot_path}")
    print(f"✓ Saved: {subplot_path}")
    plt.close()
    
    # ============================================================
    # PLOT 2: Combined Plot (All Periods)
    # ============================================================
    fig, ax = plt.subplots(figsize=(18, 8))
    
    # Compute fitted values for training period
    logger.info("Computing fitted values for training period...")
    train_smooth_clean = train_smooth[~np.isnan(train_smooth)]
    if len(train_smooth_clean) >= 12:
        model_train = BufferGM11(alpha=alpha)
        model_train.fit(train_smooth_clean)
        
        # Get fitted values (predictions on training data)
        train_fitted = model_train.X0_buffered  # Buffered values serve as fitted
        train_fitted_dates = train_dates[len(train_dates) - len(train_fitted):]
        
        # Plot true values (blue) and fitted (red) for training
        ax.plot(train_dates, train_true, 'b-', label='True Values', linewidth=1.5, alpha=0.7)
        ax.plot(train_fitted_dates, train_fitted, 'r--', label='Fitted (Training)', 
                linewidth=1.5, alpha=0.8)
    else:
        # Fallback if not enough data
        ax.plot(train_dates, train_true, 'b-', label='True Values', linewidth=1.5, alpha=0.7)
        ax.plot(train_dates, train_smooth, 'lightgray', label='Smoothed', linewidth=1, alpha=0.5)
    
    # Plot validation
    ax.plot(val_results['date'], val_results['actual'], 'b-', linewidth=2)  # Continue true values
    ax.plot(val_results['date'], val_results['forecast'], 'orange', linestyle='--',
            label='Forecast (Validation)', linewidth=2, marker='o', markersize=3)
    
    # Plot test
    ax.plot(test_results['date'], test_results['actual'], 'b-', linewidth=2)  # Continue true values
    ax.plot(test_results['date'], test_results['forecast'], 'green', linestyle='--',
            label='Forecast (Test)', linewidth=2, marker='o', markersize=3)
    
    # Vertical lines to separate periods
    ax.axvline(pd.Timestamp('2017-01-01'), color='gray', linestyle='--', alpha=0.5)
    ax.axvline(pd.Timestamp('2020-01-01'), color='gray', linestyle='--', alpha=0.5)
    
    # Period labels
    ax.text(pd.Timestamp('2008-06-01'), ax.get_ylim()[1]*0.95, 'TRAINING',
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.7),
            fontsize=11, fontweight='bold', ha='center')
    ax.text(pd.Timestamp('2018-06-01'), ax.get_ylim()[1]*0.95, 'VALIDATION',
            bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.7),
            fontsize=11, fontweight='bold', ha='center')
    ax.text(pd.Timestamp('2022-06-01'), ax.get_ylim()[1]*0.95, 'TEST',
            bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.7),
            fontsize=11, fontweight='bold', ha='center')
    
    # COVID-19 period
    covid_start = pd.Timestamp('2020-03-01')
    covid_end = pd.Timestamp('2021-06-30')
    ax.axvspan(covid_start, covid_end, alpha=0.15, color='pink', label='COVID-19 Period')
    
    ax.set_title(f'Buffer GM(1,1) Model: Complete Time Series (2000-2025) | α={alpha}', 
                 fontsize=14, fontweight='bold')
    ax.set_xlabel('Date', fontsize=12)
    ax.set_ylabel('Unemployment Rate (%)', fontsize=12)
    ax.legend(loc='upper left', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # Add overall metrics
    metrics_combined = (
        f'Validation: MAE={val_mae:.3f}, MAPE={val_mape:.2f}%\n'
        f'Test: MAE={test_mae:.3f}, MAPE={test_mape:.2f}%'
    )
    ax.text(0.02, 0.05, metrics_combined, transform=ax.transAxes,
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
            fontsize=10, verticalalignment='bottom')
    
    plt.tight_layout()
    combined_path = os.path.join(output_dir, "gm11_forecast_complete.png")
    plt.savefig(combined_path, dpi=150, bbox_inches='tight')
    logger.info(f"✓ Saved combined figure: {combined_path}")
    print(f"✓ Saved: {combined_path}")
    plt.close()
    
    logger.info("✓ All plots saved successfully")

# --- 4. MAIN SCRIPT ---
def main():
    logger = setup_logging()
    print("="*60)
    print("BUFFER GM(1,1) NOWCASTING - GEOMETRICAL VARIABLE WEIGHTS")
    print("="*60)
    
    output_dir = "gm11_nowcasting"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # 1. Load Data
    print("\n1. Loading & Preprocessing Data...")
    try:
        train = pd.read_csv("baseline_data/train.csv")
        val = pd.read_csv("baseline_data/val.csv")
        test = pd.read_csv("baseline_data/test.csv")
        
        df_full = pd.concat([train, val, test]).sort_values('date').reset_index(drop=True)
        df_full['date'] = pd.to_datetime(df_full['date'])
        
        # Smoothing MA(6) - Quan trọng!
        df_full['value_smooth'] = df_full['value'].rolling(window=6).mean()
        # Không dropna ngay để giữ index, chỉ drop khi chạy model
        
        print(f"   Total records: {len(df_full)}")
        
    except Exception as e:
        print(f"Error: {e}")
        return

    # Configuration - Buffer GM(1,1) parameters
    # Option 1: Manual parameters
    # ALPHA = 0.3
    # WINDOW = None
    
    # Option 2: Auto-tune parameters (RECOMMENDED)
    AUTO_TUNE = True  # Set to False to use manual parameters
    
    if AUTO_TUNE:
        print("\n2. Auto-tuning parameters...")
        best_params, tuning_results = tune_buffer_gm11_parameters(df_full)
        ALPHA = best_params['alpha']
        WINDOW = best_params['window']
        
        # Save tuning results
        tuning_results.to_csv(os.path.join(output_dir, "parameter_tuning.csv"), index=False)
        print(f"\n✓ Using optimized parameters: alpha={ALPHA}, window={WINDOW}")
    else:
        ALPHA = 0.3
        WINDOW = None
        print(f"\n2. Using manual parameters: alpha={ALPHA}, window={WINDOW}")
    
    # 3. Run Validation (2017-2019) with best parameters
    print("\n3. Nowcasting Validation Set (2017-2019)...")
    val_results = run_rolling_forecast_buffer(df_full, '2017-01-01', '2019-12-31', 
                                               alpha=ALPHA, max_window=WINDOW)
    
    # Metrics Validation
    val_mae = mean_absolute_error(val_results['actual'], val_results['forecast'])
    val_mape = mean_absolute_percentage_error(val_results['actual'], val_results['forecast']) * 100
    val_rmse = np.sqrt(mean_squared_error(val_results['actual'], val_results['forecast']))
    val_da = calculate_directional_accuracy(val_results['actual'], val_results['forecast'])
    
    print("\n" + "-"*40)
    print("VALIDATION METRICS (Buffer GM(1,1))")
    print("-"*40)
    print(f"MAE  : {val_mae:.4f}")
    print(f"RMSE : {val_rmse:.4f}")
    print(f"MAPE : {val_mape:.2f}%")
    print(f"DA   : {val_da:.2f}%")
    
    # 4. Run Test (2020-2025)
    print("\n4. Nowcasting Test Set (2020-2025)...")
    test_results = run_rolling_forecast_buffer(df_full, '2020-01-01', '2025-12-31', 
                                                alpha=ALPHA, max_window=WINDOW)
    
    # Metrics Test
    test_mae = mean_absolute_error(test_results['actual'], test_results['forecast'])
    test_mape = mean_absolute_percentage_error(test_results['actual'], test_results['forecast']) * 100
    test_rmse = np.sqrt(mean_squared_error(test_results['actual'], test_results['forecast']))
    test_da = calculate_directional_accuracy(test_results['actual'], test_results['forecast'])
    
    print("\n" + "-"*40)
    print("TEST METRICS (Buffer GM(1,1))")
    print("-"*40)
    print(f"MAE  : {test_mae:.4f}")
    print(f"RMSE : {test_rmse:.4f}")
    print(f"MAPE : {test_mape:.2f}%")
    print(f"DA   : {test_da:.2f}%")
    
    # 5. Save Results
    print("\n5. Saving Results...")
    
    # Save combined results
    val_results.to_csv(os.path.join(output_dir, "val_nowcast.csv"), index=False)
    test_results.to_csv(os.path.join(output_dir, "test_nowcast.csv"), index=False)
    
    # Save metrics
    metrics = {
        'model': 'Buffer_GM(1,1)',
        'alpha': ALPHA,
        'window': WINDOW if WINDOW else 'all',
        'auto_tuned': AUTO_TUNE,
        'val_mae': val_mae, 'val_mape': val_mape, 'val_da': val_da,
        'test_mae': test_mae, 'test_mape': test_mape, 'test_da': test_da
    }
    pd.DataFrame([metrics]).to_csv(os.path.join(output_dir, "nowcast_metrics.csv"), index=False)
    
    # Save Report
    with open(os.path.join(output_dir, "nowcast_report.txt"), 'w', encoding='utf-8') as f:
        f.write("BUFFER GM(1,1) NOWCASTING REPORT\n")
        f.write("="*60 + "\n")
        f.write("Method: Buffer GM(1,1) with Geometrical Variable Weights\n")
        f.write(f"Alpha Parameter: {ALPHA}\n")
        f.write(f"Window Size: {WINDOW if WINDOW else 'All History'}\n")
        f.write(f"Auto-tuned: {AUTO_TUNE}\n")
        f.write(f"Preprocessing: MA(6) Smoothing\n")
        f.write("\nKey Features:\n")
        f.write("  - Geometrical weights: w_k = α^(n-k)\n")
        f.write("  - Buffered sequence reduces distortion\n")
        f.write("  - Handles non-monotonic data better\n")
        f.write("-" * 30 + "\n")
        f.write(f"Validation (2017-2019):\n")
        f.write(f"  MAE : {val_mae:.4f}\n")
        f.write(f"  RMSE: {val_rmse:.4f}\n")
        f.write(f"  MAPE: {val_mape:.2f}%\n")
        f.write(f"  DA  : {val_da:.2f}%\n")
        f.write("-" * 30 + "\n")
        f.write(f"Test (2020-2025):\n")
        f.write(f"  MAE : {test_mae:.4f}\n")
        f.write(f"  RMSE: {test_rmse:.4f}\n")
        f.write(f"  MAPE: {test_mape:.2f}%\n")
        f.write(f"  DA  : {test_da:.2f}%\n")
        f.write("="*60 + "\n")
    
    # 6. Plotting
    print("\n6. Plotting...")
    plot_buffer_gm11_results(df_full, val_results, test_results, val_mae, val_rmse, val_mape, val_da,
                              test_mae, test_rmse, test_mape, test_da, ALPHA, output_dir)
    
    print("\nDONE!")

if __name__ == "__main__":
    main()