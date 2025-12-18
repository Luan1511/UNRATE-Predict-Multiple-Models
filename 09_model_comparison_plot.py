"""
Script: Model Comparison - Comprehensive Visualization
Vẽ biểu đồ so sánh tất cả models trên 3 giai đoạn: Training, Validation, Test
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import os
import sys
import io
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

def load_data():
    """Load dữ liệu gốc"""
    print("Loading UNRATE data...")
    df = pd.read_csv("processed_data/UNRATE.csv")
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date').reset_index(drop=True)
    
    # Split data
    train_end = '2016-12-31'
    val_end = '2019-12-31'
    
    train_df = df[df['date'] <= train_end].copy()
    val_df = df[(df['date'] > train_end) & (df['date'] <= val_end)].copy()
    test_df = df[df['date'] > val_end].copy()
    
    print(f"  Training: {len(train_df)} months")
    print(f"  Validation: {len(val_df)} months")
    print(f"  Test: {len(test_df)} months")
    
    return train_df, val_df, test_df

def load_model_forecasts():
    """Load forecasts từ tất cả models"""
    print("\nLoading model forecasts...")
    
    forecasts = {}
    
    # 1. ARIMA NonOutline (04b)
    try:
        arima_val = pd.read_csv("arima_nonoutline/val_forecast.csv")['forecast'].values
        arima_test = pd.read_csv("arima_nonoutline/test_forecast_full.csv")['forecast'].values
        forecasts['ARIMA_NonOutline'] = {
            'val': arima_val,
            'test': arima_test,
            'color': '#1f77b4',  # Blue
            'label': 'ARIMA (UNRATE)'
        }
        print("  ✓ ARIMA NonOutline")
    except Exception as e:
        print(f"  ✗ ARIMA NonOutline: {e}")
    
    # 2. Buffer GM(1,1) NonOutline (05b)
    try:
        gm11_val = pd.read_csv("gm11_nonoutline/val_forecast.csv")['forecast'].values
        gm11_test = pd.read_csv("gm11_nonoutline/test_forecast_full.csv")['forecast'].values
        gm11_train = pd.read_csv("gm11_nonoutline/val_forecast.csv")  # Placeholder for train fitted
        forecasts['GM11_NonOutline'] = {
            'val': gm11_val,
            'test': gm11_test,
            'color': '#ff7f0e',  # Orange
            'label': 'Buffer GM(1,1) (UNRATE)'
        }
        print("  ✓ Buffer GM(1,1) NonOutline")
    except Exception as e:
        print(f"  ✗ Buffer GM(1,1) NonOutline: {e}")
    
    # 3. LightGBM UNRATE only NonOutline (06b)
    try:
        lgbm_unrate_val = pd.read_csv("lightgbm_unrate_nonoutline/val_forecast.csv")['forecast'].values
        lgbm_unrate_test = pd.read_csv("lightgbm_unrate_nonoutline/test_forecast_full.csv")['forecast'].values
        forecasts['LightGBM_UNRATE_NonOutline'] = {
            'val': lgbm_unrate_val,
            'test': lgbm_unrate_test,
            'color': '#2ca02c',  # Green
            'label': 'LightGBM (UNRATE)'
        }
        print("  ✓ LightGBM UNRATE NonOutline")
    except Exception as e:
        print(f"  ✗ LightGBM UNRATE NonOutline: {e}")
    
    # 4. LightGBM Full Features (06) - from lightgbm_data
    try:
        lgbm_full_val = pd.read_csv("lightgbm_data/val_forecast.csv")['forecast'].values
        lgbm_full_test = pd.read_csv("lightgbm_data/test_forecast.csv")['forecast'].values
        forecasts['LightGBM_Full'] = {
            'val': lgbm_full_val,
            'test': lgbm_full_test,
            'color': '#d62728',  # Red
            'label': 'LightGBM (Full Features)'
        }
        print("  ✓ LightGBM Full Features")
    except Exception as e:
        print(f"  ✗ LightGBM Full Features: {e}")
    
    # 5. LSTM UNRATE only NonOutline (07b)
    try:
        lstm_unrate_val = pd.read_csv("lstm_unrate_nonoutline/val_forecast.csv")['forecast'].values
        lstm_unrate_test = pd.read_csv("lstm_unrate_nonoutline/test_forecast_full.csv")['forecast'].values
        forecasts['LSTM_UNRATE_NonOutline'] = {
            'val': lstm_unrate_val,
            'test': lstm_unrate_test,
            'color': '#9467bd',  # Purple
            'label': 'LSTM (UNRATE)'
        }
        print("  ✓ LSTM UNRATE NonOutline")
    except Exception as e:
        print(f"  ✗ LSTM UNRATE NonOutline: {e}")
    
    # 6. LSTM Full Features (07) - from lstm_data
    try:
        lstm_full_val = pd.read_csv("lstm_data/val_forecast.csv")['forecast'].values
        lstm_full_test = pd.read_csv("lstm_data/test_forecast.csv")['forecast'].values
        forecasts['LSTM_Full'] = {
            'val': lstm_full_val,
            'test': lstm_full_test,
            'color': '#8c564b',  # Brown
            'label': 'LSTM (Full Features)'
        }
        print("  ✓ LSTM Full Features")
    except Exception as e:
        print(f"  ✗ LSTM Full Features: {e}")
    
    return forecasts

def load_training_fitted():
    """Load fitted values từ training period của các models"""
    print("\nLoading training fitted values...")
    
    fitted = {}
    
    # ARIMA fitted (from baseline_data)
    try:
        baseline_metrics = pd.read_csv("baseline_data/baseline_metrics.csv")
        # Need to reload from baseline to get fitted values
        # For now, skip training fitted for ARIMA
        print("  ! ARIMA training fitted not available")
    except Exception as e:
        print(f"  ✗ ARIMA fitted: {e}")
    
    return fitted

def plot_comprehensive_comparison(train_df, val_df, test_df, forecasts, output_dir="."):
    """Vẽ biểu đồ tổng hợp so sánh - 2 plots riêng biệt cho Val và Test"""
    print("\nCreating comparison plots...")
    
    # ========== Plot 1: Validation Period ==========
    fig1, ax1 = plt.subplots(1, 1, figsize=(20, 10))
    
    # Plot true values
    ax1.plot(val_df['date'], val_df['value'], 
             color='black', linewidth=3.5, label='True Values', alpha=0.9, zorder=1)
    
    # Plot all model forecasts
    for model_name, data in forecasts.items():
        if 'val' in data and len(data['val']) > 0:
            # Truncate to match val_df length
            forecast_len = min(len(data['val']), len(val_df))
            ax1.plot(val_df['date'].iloc[:forecast_len], data['val'][:forecast_len], 
                     color=data['color'], linestyle='--', linewidth=2.5, 
                     label=data['label'], alpha=0.8, marker='o', markersize=5)
    
    ax1.set_title('Validation Period: Model Comparison (2017-2019)', 
                  fontsize=18, fontweight='bold', pad=20)
    ax1.set_xlabel('Date', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Unemployment Rate (%)', fontsize=14, fontweight='bold')
    ax1.legend(loc='upper right', fontsize=20, ncol=2, framealpha=0.95, fancybox=True)
    ax1.grid(True, alpha=0.3, linestyle='--')
    ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    ax1.tick_params(axis='both', labelsize=11)
    
    plt.tight_layout()
    
    # Save validation plot
    val_output_path = os.path.join(output_dir, "model_comparison_validation.png")
    plt.savefig(val_output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"  ✓ Saved: {val_output_path}")
    
    # ========== Plot 2: Test Period ==========
    fig2, ax2 = plt.subplots(1, 1, figsize=(20, 10))
    
    # Plot true values
    ax2.plot(test_df['date'], test_df['value'], 
             color='black', linewidth=3.5, label='True Values', alpha=0.9, zorder=1)
    
    # Plot all model forecasts
    for model_name, data in forecasts.items():
        if 'test' in data and len(data['test']) > 0:
            # Truncate to match test_df length
            forecast_len = min(len(data['test']), len(test_df))
            ax2.plot(test_df['date'].iloc[:forecast_len], data['test'][:forecast_len], 
                     color=data['color'], linestyle='--', linewidth=2.5, 
                     label=data['label'], alpha=0.8, marker='s', markersize=5)
    
    # Highlight COVID-19 period
    covid_start = pd.to_datetime('2020-03-01')
    covid_end = pd.to_datetime('2021-06-30')
    ax2.axvspan(covid_start, covid_end, alpha=0.15, color='red', 
                label='COVID-19 Period (Excluded from Training)', zorder=0)
    
    ax2.set_title('Test Period: Model Comparison (2020-2025)', 
                  fontsize=18, fontweight='bold', pad=20)
    ax2.set_xlabel('Date', fontsize=14, fontweight='bold')
    ax2.set_ylabel('Unemployment Rate (%)', fontsize=14, fontweight='bold')
    ax2.legend(loc='upper right', fontsize=20, ncol=2, framealpha=0.95, fancybox=True)
    ax2.grid(True, alpha=0.3, linestyle='--')
    ax2.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    ax2.tick_params(axis='both', labelsize=11)
    
    plt.tight_layout()
    
    # Save test plot
    test_output_path = os.path.join(output_dir, "model_comparison_test.png")
    plt.savefig(test_output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"  ✓ Saved: {test_output_path}")
    
    return val_output_path, test_output_path

def create_metrics_comparison_table(forecasts, val_df, test_df, output_dir="."):
    """Tạo bảng so sánh metrics của tất cả models"""
    print("\nCreating metrics comparison table...")
    
    from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error
    
    def calc_da(y_true, y_pred):
        true_dir = np.sign(np.diff(y_true))
        pred_dir = np.sign(np.diff(y_pred))
        correct = (true_dir == pred_dir).sum()
        return (correct / len(true_dir)) * 100 if len(true_dir) > 0 else 0.0
    
    metrics_list = []
    
    for model_name, data in forecasts.items():
        # Validation metrics
        if 'val' in data and len(data['val']) > 0:
            forecast_len = min(len(data['val']), len(val_df))
            val_true = val_df['value'].values[:forecast_len]
            val_pred = data['val'][:forecast_len]
            
            val_mae = mean_absolute_error(val_true, val_pred)
            val_rmse = np.sqrt(mean_squared_error(val_true, val_pred))
            val_mape = mean_absolute_percentage_error(val_true, val_pred) * 100
            val_da = calc_da(val_true, val_pred)
        else:
            val_mae = val_rmse = val_mape = val_da = np.nan
        
        # Test metrics
        if 'test' in data and len(data['test']) > 0:
            forecast_len = min(len(data['test']), len(test_df))
            test_true = test_df['value'].values[:forecast_len]
            test_pred = data['test'][:forecast_len]
            
            test_mae = mean_absolute_error(test_true, test_pred)
            test_rmse = np.sqrt(mean_squared_error(test_true, test_pred))
            test_mape = mean_absolute_percentage_error(test_true, test_pred) * 100
            test_da = calc_da(test_true, test_pred)
        else:
            test_mae = test_rmse = test_mape = test_da = np.nan
        
        metrics_list.append({
            'Model': data['label'],
            'Val_MAE': val_mae,
            'Val_RMSE': val_rmse,
            'Val_MAPE': val_mape,
            'Val_DA': val_da,
            'Test_MAE': test_mae,
            'Test_RMSE': test_rmse,
            'Test_MAPE': test_mape,
            'Test_DA': test_da
        })
    
    metrics_df = pd.DataFrame(metrics_list)
    
    # Sort by Test MAE
    metrics_df = metrics_df.sort_values('Test_MAE')
    
    # Save to CSV
    output_path = os.path.join(output_dir, "model_comparison_metrics.csv")
    metrics_df.to_csv(output_path, index=False, float_format='%.4f')
    
    print(f"✓ Saved: {output_path}")
    
    # Print table
    print("\n" + "="*100)
    print("MODEL COMPARISON METRICS")
    print("="*100)
    print(metrics_df.to_string(index=False))
    print("="*100)
    
    return metrics_df

def create_comparison_report(metrics_df, output_dir="."):
    """Tạo báo cáo so sánh"""
    print("\nCreating comparison report...")
    
    report = []
    report.append("="*100)
    report.append("MODEL COMPARISON REPORT")
    report.append("="*100)
    report.append(f"\nGenerated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    report.append("\n" + "="*100)
    report.append("MODELS COMPARED")
    report.append("="*100)
    report.append("\n1. ARIMA (UNRATE only, COVID outliers excluded)")
    report.append("2. Buffer GM(1,1) (UNRATE only, COVID outliers excluded)")
    report.append("3. LightGBM (UNRATE only, COVID outliers excluded)")
    report.append("4. LightGBM (Full features: UNRATE + ICSA + PAYEMS)")
    report.append("5. LSTM (UNRATE only, COVID outliers excluded)")
    report.append("6. LSTM (Full features: UNRATE + ICSA + PAYEMS)")
    
    report.append("\n" + "="*100)
    report.append("VALIDATION PERIOD RANKING (2017-2019)")
    report.append("="*100)
    val_ranking = metrics_df.sort_values('Val_MAE')[['Model', 'Val_MAE', 'Val_MAPE', 'Val_DA']]
    report.append("\n" + val_ranking.to_string(index=False))
    
    report.append("\n" + "="*100)
    report.append("TEST PERIOD RANKING (2020-2025)")
    report.append("="*100)
    test_ranking = metrics_df.sort_values('Test_MAE')[['Model', 'Test_MAE', 'Test_MAPE', 'Test_DA']]
    report.append("\n" + test_ranking.to_string(index=False))
    
    report.append("\n" + "="*100)
    report.append("KEY FINDINGS")
    report.append("="*100)
    
    best_val = metrics_df.loc[metrics_df['Val_MAE'].idxmin()]
    best_test = metrics_df.loc[metrics_df['Test_MAE'].idxmin()]
    
    report.append(f"\nBest Validation Performance:")
    report.append(f"  Model: {best_val['Model']}")
    report.append(f"  MAE: {best_val['Val_MAE']:.4f}")
    report.append(f"  MAPE: {best_val['Val_MAPE']:.2f}%")
    report.append(f"  DA: {best_val['Val_DA']:.2f}%")
    
    report.append(f"\nBest Test Performance:")
    report.append(f"  Model: {best_test['Model']}")
    report.append(f"  MAE: {best_test['Test_MAE']:.4f}")
    report.append(f"  MAPE: {best_test['Test_MAPE']:.2f}%")
    report.append(f"  DA: {best_test['Test_DA']:.2f}%")
    
    report.append("\n" + "="*100)
    report.append("OBSERVATIONS")
    report.append("="*100)
    report.append("\n• COVID-19 period (Mar 2020 - Jun 2021) excluded from training for NonOutline models")
    report.append("• Full feature models use UNRATE + ICSA + PAYEMS with 26+ engineered features")
    report.append("• UNRATE-only models use univariate time series (lags, MA, growth rates)")
    report.append("• Buffer GM(1,1) uses geometrical variable weights (α=0.7, window=48)")
    report.append("• Test period includes unprecedented COVID shock, affecting all models")
    
    report.append("\n" + "="*100)
    report.append("END OF REPORT")
    report.append("="*100)
    
    report_text = "\n".join(report)
    
    # Save report
    output_path = os.path.join(output_dir, "model_comparison_report.txt")
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(report_text)
    
    print(f"✓ Saved: {output_path}")
    
    return report_text

def main():
    """Main function"""
    print("="*100)
    print("MODEL COMPARISON - COMPREHENSIVE VISUALIZATION")
    print("="*100)
    
    output_dir = "model_comparison"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"\nCreated output directory: {output_dir}/")
    
    # Load data
    train_df, val_df, test_df = load_data()
    
    # Load all model forecasts
    forecasts = load_model_forecasts()
    
    if len(forecasts) == 0:
        print("\n✗ No model forecasts found! Please run the models first.")
        return
    
    print(f"\n✓ Loaded {len(forecasts)} models")
    
    # Create comprehensive plot
    plot_comprehensive_comparison(train_df, val_df, test_df, forecasts, output_dir)
    
    # Create metrics comparison table
    metrics_df = create_metrics_comparison_table(forecasts, val_df, test_df, output_dir)
    
    # Create comparison report
    create_comparison_report(metrics_df, output_dir)
    
    print("\n" + "="*100)
    print("DONE!")
    print("="*100)
    print(f"\nAll results saved to: {output_dir}/")
    print("\nFiles created:")
    print("  1. model_comparison_validation.png - Validation period comparison")
    print("  2. model_comparison_test.png - Test period comparison")
    print("  3. model_comparison_metrics.csv - Detailed metrics")
    print("  4. model_comparison_report.txt - Summary report")

if __name__ == "__main__":
    main()
