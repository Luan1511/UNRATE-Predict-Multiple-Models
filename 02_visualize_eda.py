"""
Script EDA (Exploratory Data Analysis) đầy đủ cho dự án Nowcasting UNRATE
Thực hiện theo PHASE 1: Data Preparation & EDA
"""
import sys
import io
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from datetime import datetime
from scipy import stats
from statsmodels.tsa.stattools import adfuller, ccf
import logging

if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

# Setup logging
def setup_logging():
    log_dir = "logs"
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    
    log_file = os.path.join(log_dir, f"eda_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    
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
    logger.info("Bắt đầu Exploratory Data Analysis (EDA)")
    logger.info("="*60)
    
    return logger, log_file

plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

def load_processed_data(data_dir="processed_data"):
    """
    Load dữ liệu đã xử lý
    
    Args:
        data_dir: Thư mục chứa dữ liệu processed
        
    Returns:
        Dictionary chứa các DataFrame
    """
    logger = logging.getLogger(__name__)
    logger.info(f"Đang load dữ liệu từ: {os.path.abspath(data_dir)}")
    
    data = {}
    
    for file_name in ['UNRATE.csv', 'PAYEMS.csv', 'ICSA.csv']:
        file_path = os.path.join(data_dir, file_name)
        if os.path.exists(file_path):
            series_id = file_name.replace('.csv', '')
            df = pd.read_csv(file_path)
            df['date'] = pd.to_datetime(df['date'])
            data[series_id] = df
            logger.info(f"✓ Load {series_id}: {len(df)} dòng, {df.shape[1]} cột | {df['date'].min().date()} → {df['date'].max().date()}")
            print(f"✓ Đã load {series_id}: {len(df)} dòng")
        else:
            logger.warning(f"File không tồn tại: {file_path}")
    
    return data

def plot_time_series(data, output_dir="visualizations/eda"):
    """
    Vẽ biểu đồ time series cho cả 3 biến (2000-2025)
    """
    logger = logging.getLogger(__name__)
    logger.info("Tạo time series plots...")
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    fig, axes = plt.subplots(3, 1, figsize=(14, 10))
    fig.suptitle('Time Series Analysis: UNRATE, PAYEMS, ICSA (2000-2025)', 
                 fontsize=16, fontweight='bold')
    
    # UNRATE
    df_unrate = data['UNRATE']
    axes[0].plot(df_unrate['date'], df_unrate['value'], 
                 color='#e74c3c', linewidth=1.5, label='UNRATE')
    axes[0].fill_between(df_unrate['date'], df_unrate['value'], 
                          alpha=0.3, color='#e74c3c')
    axes[0].set_ylabel('Unemployment Rate (%)', fontsize=11, fontweight='bold')
    axes[0].set_title('US Unemployment Rate (UNRATE)', fontsize=12)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc='upper right')
    
    # COVID-19 period highlight
    axes[0].axvspan(pd.Timestamp('2020-03-01'), pd.Timestamp('2021-12-31'), 
                     alpha=0.2, color='gray', label='COVID-19')
    
    # PAYEMS
    df_payems = data['PAYEMS']
    axes[1].plot(df_payems['date'], df_payems['value']/1000, 
                 color='#3498db', linewidth=1.5, label='PAYEMS')
    axes[1].fill_between(df_payems['date'], df_payems['value']/1000, 
                          alpha=0.3, color='#3498db')
    axes[1].set_ylabel('Employment (Millions)', fontsize=11, fontweight='bold')
    axes[1].set_title('Total Nonfarm Payroll Employment (PAYEMS)', fontsize=12)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc='lower right')
    axes[1].axvspan(pd.Timestamp('2020-03-01'), pd.Timestamp('2021-12-31'), 
                     alpha=0.2, color='gray')
    
    # ICSA
    df_icsa = data['ICSA']
    axes[2].plot(df_icsa['date'], df_icsa['value']/1000, 
                 color='#2ecc71', linewidth=1, label='ICSA', alpha=0.8)
    axes[2].fill_between(df_icsa['date'], df_icsa['value']/1000, 
                          alpha=0.2, color='#2ecc71')
    axes[2].set_ylabel('Initial Claims (Thousands)', fontsize=11, fontweight='bold')
    axes[2].set_xlabel('Date', fontsize=11, fontweight='bold')
    axes[2].set_title('Initial Jobless Claims (ICSA)', fontsize=12)
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(loc='upper right')
    axes[2].axvspan(pd.Timestamp('2020-03-01'), pd.Timestamp('2021-12-31'), 
                     alpha=0.2, color='gray')
    
    plt.tight_layout()
    
    output_path = os.path.join(output_dir, 'timeseries_overview.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    logger.info(f"✓ Saved: {output_path}")
    print(f"✓ Đã lưu: timeseries_overview.png")
    plt.close()

def plot_correlation_analysis(data, output_dir="visualizations/eda"):
    """
    Tính và vẽ correlation matrix (Pearson, Spearman)
    """
    logger = logging.getLogger(__name__)
    logger.info("Tính correlation matrix...")
    
    # Prepare data - merge 3 series theo tháng
    df_unrate = data['UNRATE'][['date', 'value']].rename(columns={'value': 'UNRATE'})
    df_payems = data['PAYEMS'][['date', 'value']].rename(columns={'value': 'PAYEMS'})
    
    # Aggregate ICSA to monthly (average)
    df_icsa = data['ICSA'].copy()
    df_icsa['year_month'] = df_icsa['date'].dt.to_period('M')
    df_icsa_monthly = df_icsa.groupby('year_month')['value'].mean().reset_index()
    df_icsa_monthly['date'] = df_icsa_monthly['year_month'].dt.to_timestamp()
    df_icsa_monthly = df_icsa_monthly[['date', 'value']].rename(columns={'value': 'ICSA'})
    
    # Merge
    df_merged = df_unrate.merge(df_payems, on='date', how='inner')
    df_merged = df_merged.merge(df_icsa_monthly, on='date', how='inner')
    
    logger.info(f"Merged data: {len(df_merged)} months")
    
    # Calculate correlations
    pearson_corr = df_merged[['UNRATE', 'PAYEMS', 'ICSA']].corr(method='pearson')
    spearman_corr = df_merged[['UNRATE', 'PAYEMS', 'ICSA']].corr(method='spearman')
    
    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Correlation Analysis: UNRATE, PAYEMS, ICSA', 
                 fontsize=14, fontweight='bold')
    
    # Pearson
    sns.heatmap(pearson_corr, annot=True, fmt='.3f', cmap='coolwarm', 
                center=0, vmin=-1, vmax=1, square=True, 
                linewidths=1, cbar_kws={"shrink": 0.8}, ax=axes[0])
    axes[0].set_title('Pearson Correlation', fontsize=12)
    
    # Spearman
    sns.heatmap(spearman_corr, annot=True, fmt='.3f', cmap='coolwarm', 
                center=0, vmin=-1, vmax=1, square=True, 
                linewidths=1, cbar_kws={"shrink": 0.8}, ax=axes[1])
    axes[1].set_title('Spearman Correlation', fontsize=12)
    
    plt.tight_layout()
    
    output_path = os.path.join(output_dir, 'correlation_matrix.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    logger.info(f"✓ Saved: {output_path}")
    
    # Log correlation values
    logger.info("\nPearson Correlation:")
    logger.info(f"UNRATE vs ICSA: {pearson_corr.loc['UNRATE', 'ICSA']:.3f}")
    logger.info(f"UNRATE vs PAYEMS: {pearson_corr.loc['UNRATE', 'PAYEMS']:.3f}")
    
    print(f"✓ Đã lưu: correlation_matrix.png")
    plt.close()
    
    return df_merged

def plot_scatter_analysis(df_merged, output_dir="visualizations/eda"):
    """
    Vẽ scatter plots: ICSA vs UNRATE, PAYEMS vs UNRATE
    """
    logger = logging.getLogger(__name__)
    logger.info("Tạo scatter plots...")
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Scatter Plot Analysis: Relationships with UNRATE', 
                 fontsize=14, fontweight='bold')
    
    # ICSA vs UNRATE
    axes[0].scatter(df_merged['ICSA']/1000, df_merged['UNRATE'], 
                    alpha=0.6, s=30, color='#2ecc71', edgecolors='black', linewidth=0.5)
    
    # Fit line
    z = np.polyfit(df_merged['ICSA']/1000, df_merged['UNRATE'], 1)
    p = np.poly1d(z)
    axes[0].plot(df_merged['ICSA']/1000, p(df_merged['ICSA']/1000), 
                 "r--", linewidth=2, alpha=0.8, label=f'Fit: y={z[0]:.3f}x+{z[1]:.2f}')
    
    axes[0].set_xlabel('ICSA (Thousands)', fontsize=11, fontweight='bold')
    axes[0].set_ylabel('UNRATE (%)', fontsize=11, fontweight='bold')
    axes[0].set_title('Initial Claims vs Unemployment Rate', fontsize=12)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()
    
    # PAYEMS vs UNRATE
    axes[1].scatter(df_merged['PAYEMS']/1000, df_merged['UNRATE'], 
                    alpha=0.6, s=30, color='#3498db', edgecolors='black', linewidth=0.5)
    
    # Fit line
    z2 = np.polyfit(df_merged['PAYEMS']/1000, df_merged['UNRATE'], 1)
    p2 = np.poly1d(z2)
    axes[1].plot(df_merged['PAYEMS']/1000, p2(df_merged['PAYEMS']/1000), 
                 "r--", linewidth=2, alpha=0.8, label=f'Fit: y={z2[0]:.3f}x+{z2[1]:.2f}')
    
    axes[1].set_xlabel('PAYEMS (Millions)', fontsize=11, fontweight='bold')
    axes[1].set_ylabel('UNRATE (%)', fontsize=11, fontweight='bold')
    axes[1].set_title('Nonfarm Payrolls vs Unemployment Rate', fontsize=12)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    
    plt.tight_layout()
    
    output_path = os.path.join(output_dir, 'scatter_relationships.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    logger.info(f"✓ Saved: {output_path}")
    print(f"✓ Đã lưu: scatter_relationships.png")
    plt.close()

def analyze_distributions(data, output_dir="visualizations/eda"):
    """
    Phân tích phân phối: histogram, kurtosis, skewness
    """
    logger = logging.getLogger(__name__)
    logger.info("Phân tích phân phối dữ liệu...")
    
    fig, axes = plt.subplots(3, 2, figsize=(14, 12))
    fig.suptitle('Distribution Analysis: Histogram & Q-Q Plot', 
                 fontsize=14, fontweight='bold')
    
    series_list = [
        ('UNRATE', '#e74c3c', data['UNRATE']['value']),
        ('PAYEMS', '#3498db', data['PAYEMS']['value']/1000),
        ('ICSA', '#2ecc71', data['ICSA']['value']/1000)
    ]
    
    for i, (name, color, values) in enumerate(series_list):
        # Histogram
        axes[i, 0].hist(values, bins=50, color=color, alpha=0.7, edgecolor='black')
        axes[i, 0].axvline(values.mean(), color='red', linestyle='--', 
                           linewidth=2, label=f'Mean: {values.mean():.2f}')
        axes[i, 0].axvline(values.median(), color='green', linestyle='--', 
                           linewidth=2, label=f'Median: {values.median():.2f}')
        axes[i, 0].set_xlabel('Value', fontsize=10)
        axes[i, 0].set_ylabel('Frequency', fontsize=10)
        axes[i, 0].set_title(f'{name} Distribution', fontsize=11, fontweight='bold')
        axes[i, 0].legend()
        axes[i, 0].grid(True, alpha=0.3)
        
        # Q-Q Plot
        stats.probplot(values, dist="norm", plot=axes[i, 1])
        axes[i, 1].set_title(f'{name} Q-Q Plot', fontsize=11, fontweight='bold')
        axes[i, 1].grid(True, alpha=0.3)
        
        # Calculate statistics
        skewness = stats.skew(values)
        kurtosis_val = stats.kurtosis(values)
        
        logger.info(f"\n{name} Statistics:")
        logger.info(f"  Mean: {values.mean():.2f}")
        logger.info(f"  Median: {values.median():.2f}")
        logger.info(f"  Std: {values.std():.2f}")
        logger.info(f"  Skewness: {skewness:.3f}")
        logger.info(f"  Kurtosis: {kurtosis_val:.3f}")
        
        # Add text box with stats
        textstr = f'Skewness: {skewness:.3f}\nKurtosis: {kurtosis_val:.3f}'
        props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
        axes[i, 0].text(0.05, 0.95, textstr, transform=axes[i, 0].transAxes, 
                        fontsize=9, verticalalignment='top', bbox=props)
    
    plt.tight_layout()
    
    output_path = os.path.join(output_dir, 'distribution_analysis.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    logger.info(f"✓ Saved: {output_path}")
    print(f"✓ Đã lưu: distribution_analysis.png")
    plt.close()

def test_stationarity(data, output_dir="visualizations/eda"):
    """
    Kiểm định stationarity (ADF test) cho từng chuỗi
    """
    logger = logging.getLogger(__name__)
    logger.info("\nKiểm định Stationarity (Augmented Dickey-Fuller Test):")
    logger.info("="*60)
    
    results = []
    
    for series_name, df in data.items():
        values = df['value'].dropna()
        
        # ADF test
        adf_result = adfuller(values, autolag='AIC')
        
        is_stationary = adf_result[1] < 0.05
        
        result = {
            'Series': series_name,
            'ADF Statistic': adf_result[0],
            'p-value': adf_result[1],
            'Critical Values (1%)': adf_result[4]['1%'],
            'Critical Values (5%)': adf_result[4]['5%'],
            'Critical Values (10%)': adf_result[4]['10%'],
            'Stationary': 'Yes' if is_stationary else 'No'
        }
        
        results.append(result)
        
        logger.info(f"\n{series_name}:")
        logger.info(f"  ADF Statistic: {adf_result[0]:.4f}")
        logger.info(f"  p-value: {adf_result[1]:.4f}")
        logger.info(f"  Critical Values:")
        logger.info(f"    1%: {adf_result[4]['1%']:.4f}")
        logger.info(f"    5%: {adf_result[4]['5%']:.4f}")
        logger.info(f"    10%: {adf_result[4]['10%']:.4f}")
        logger.info(f"  Stationary: {'Yes (p < 0.05)' if is_stationary else 'No (p >= 0.05)'}")
        
        print(f"✓ {series_name}: {'Stationary' if is_stationary else 'Non-stationary'} (p={adf_result[1]:.4f})")
    
    # Create summary table
    df_results = pd.DataFrame(results)
    
    # Save to CSV
    output_path = os.path.join(output_dir, 'stationarity_test_results.csv')
    df_results.to_csv(output_path, index=False)
    logger.info(f"\n✓ Saved: {output_path}")
    
    return df_results

def plot_cross_correlation(df_merged, output_dir="visualizations/eda"):
    """
    Tính cross-correlation function (CCF) để tìm optimal lag giữa ICSA → UNRATE
    """
    logger = logging.getLogger(__name__)
    logger.info("\nTính Cross-Correlation Function (CCF)...")
    
    fig, axes = plt.subplots(2, 1, figsize=(14, 8))
    fig.suptitle('Cross-Correlation Analysis with UNRATE', 
                 fontsize=14, fontweight='bold')
    
    max_lags = 24
    
    # ICSA vs UNRATE
    ccf_icsa = ccf(df_merged['UNRATE'], df_merged['ICSA'], adjusted=False)[:max_lags+1]
    lags = np.arange(0, max_lags+1)
    
    axes[0].stem(lags, ccf_icsa, linefmt='g-', markerfmt='go', basefmt='k-')
    axes[0].axhline(y=0, color='k', linestyle='-', linewidth=0.5)
    axes[0].axhline(y=1.96/np.sqrt(len(df_merged)), color='r', linestyle='--', 
                    linewidth=1, label='95% Confidence')
    axes[0].axhline(y=-1.96/np.sqrt(len(df_merged)), color='r', linestyle='--', linewidth=1)
    axes[0].set_xlabel('Lag (months)', fontsize=11)
    axes[0].set_ylabel('CCF', fontsize=11)
    axes[0].set_title('Cross-Correlation: ICSA → UNRATE', fontsize=12, fontweight='bold')
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()
    
    # Find optimal lag for ICSA
    optimal_lag_icsa = np.argmax(np.abs(ccf_icsa[1:])) + 1
    logger.info(f"ICSA → UNRATE:")
    logger.info(f"  Optimal lag: {optimal_lag_icsa} months")
    logger.info(f"  Max CCF: {ccf_icsa[optimal_lag_icsa]:.3f}")
    
    # PAYEMS vs UNRATE
    ccf_payems = ccf(df_merged['UNRATE'], df_merged['PAYEMS'], adjusted=False)[:max_lags+1]
    
    axes[1].stem(lags, ccf_payems, linefmt='b-', markerfmt='bo', basefmt='k-')
    axes[1].axhline(y=0, color='k', linestyle='-', linewidth=0.5)
    axes[1].axhline(y=1.96/np.sqrt(len(df_merged)), color='r', linestyle='--', 
                    linewidth=1, label='95% Confidence')
    axes[1].axhline(y=-1.96/np.sqrt(len(df_merged)), color='r', linestyle='--', linewidth=1)
    axes[1].set_xlabel('Lag (months)', fontsize=11)
    axes[1].set_ylabel('CCF', fontsize=11)
    axes[1].set_title('Cross-Correlation: PAYEMS → UNRATE', fontsize=12, fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    
    # Find optimal lag for PAYEMS
    optimal_lag_payems = np.argmax(np.abs(ccf_payems[1:])) + 1
    logger.info(f"PAYEMS → UNRATE:")
    logger.info(f"  Optimal lag: {optimal_lag_payems} months")
    logger.info(f"  Max CCF: {ccf_payems[optimal_lag_payems]:.3f}")
    
    plt.tight_layout()
    
    output_path = os.path.join(output_dir, 'cross_correlation.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    logger.info(f"✓ Saved: {output_path}")
    print(f"✓ Đã lưu: cross_correlation.png")
    plt.close()

def create_summary_report(data, df_merged, stationarity_results, output_dir="visualizations/eda"):
    """
    Tạo summary report tổng hợp
    """
    logger = logging.getLogger(__name__)
    logger.info("\nTạo summary report...")
    
    report = []
    report.append("="*80)
    report.append("EXPLORATORY DATA ANALYSIS (EDA) SUMMARY REPORT")
    report.append("="*80)
    report.append(f"\nGenerated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report.append("\n" + "="*80)
    report.append("1. DATA OVERVIEW")
    report.append("="*80)
    
    for series_name, df in data.items():
        report.append(f"\n{series_name}:")
        report.append(f"  Total observations: {len(df)}")
        report.append(f"  Date range: {df['date'].min().date()} to {df['date'].max().date()}")
        report.append(f"  Missing values: {df['value'].isna().sum()}")
        report.append(f"  Mean: {df['value'].mean():.2f}")
        report.append(f"  Std: {df['value'].std():.2f}")
        report.append(f"  Min: {df['value'].min():.2f}")
        report.append(f"  Max: {df['value'].max():.2f}")
    
    report.append("\n" + "="*80)
    report.append("2. CORRELATION ANALYSIS (Monthly Data)")
    report.append("="*80)
    
    corr_matrix = df_merged[['UNRATE', 'PAYEMS', 'ICSA']].corr(method='pearson')
    report.append(f"\nPearson Correlation:")
    report.append(f"  UNRATE vs ICSA: {corr_matrix.loc['UNRATE', 'ICSA']:.3f}")
    report.append(f"  UNRATE vs PAYEMS: {corr_matrix.loc['UNRATE', 'PAYEMS']:.3f}")
    report.append(f"  ICSA vs PAYEMS: {corr_matrix.loc['ICSA', 'PAYEMS']:.3f}")
    
    report.append("\n" + "="*80)
    report.append("3. STATIONARITY TEST (ADF)")
    report.append("="*80)
    
    for _, row in stationarity_results.iterrows():
        report.append(f"\n{row['Series']}:")
        report.append(f"  ADF Statistic: {row['ADF Statistic']:.4f}")
        report.append(f"  p-value: {row['p-value']:.4f}")
        report.append(f"  Stationary: {row['Stationary']}")
    
    report.append("\n" + "="*80)
    report.append("4. KEY FINDINGS")
    report.append("="*80)
    
    report.append("\n• Time Series Patterns:")
    report.append("  - UNRATE shows clear business cycle patterns")
    report.append("  - Significant spike during COVID-19 (2020)")
    report.append("  - PAYEMS has long-term upward trend")
    report.append("  - ICSA is highly volatile with seasonal patterns")
    
    report.append("\n• Relationships:")
    report.append("  - ICSA positively correlated with UNRATE (leading indicator)")
    report.append("  - PAYEMS negatively correlated with UNRATE (inverse relationship)")
    
    report.append("\n• Distribution:")
    report.append("  - All series show some non-normality")
    report.append("  - ICSA has right skew due to COVID spike")
    
    report.append("\n" + "="*80)
    report.append("END OF REPORT")
    report.append("="*80)
    
    # Save report
    report_text = "\n".join(report)
    output_path = os.path.join(output_dir, 'eda_summary_report.txt')
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(report_text)
    
    logger.info(f"✓ Saved: {output_path}")
    print(f"✓ Đã lưu: eda_summary_report.txt")

def main():
    """
    Hàm main thực hiện EDA đầy đủ
    """
    # Setup
    logger, log_file = setup_logging()
    
    print("=" * 60)
    print("EXPLORATORY DATA ANALYSIS (EDA)")
    print("=" * 60)
    
    output_dir = "visualizations/eda"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        logger.info(f"Tạo thư mục: {output_dir}")
    
    # Load data
    data = load_processed_data("processed_data")
    
    if not data:
        logger.error("Không tìm thấy dữ liệu trong processed_data/")
        print("\n⚠️  Không tìm thấy dữ liệu!")
        print("Vui lòng chạy 03_process_data.py trước")
        return
    
    print("\n" + "=" * 60)
    print("PHÂN TÍCH DỮ LIỆU")
    print("=" * 60)
    
    # 1. Time Series Plots
    print("\n1. Vẽ time series plots...")
    plot_time_series(data, output_dir)
    
    # 2. Correlation Analysis
    print("\n2. Phân tích correlation...")
    df_merged = plot_correlation_analysis(data, output_dir)
    
    # 3. Scatter Plots
    print("\n3. Vẽ scatter plots...")
    plot_scatter_analysis(df_merged, output_dir)
    
    # 4. Distribution Analysis
    print("\n4. Phân tích phân phối...")
    analyze_distributions(data, output_dir)
    
    # 5. Stationarity Test
    print("\n5. Kiểm định stationarity...")
    stationarity_results = test_stationarity(data, output_dir)
    
    # 6. Cross-Correlation
    print("\n6. Tính cross-correlation...")
    plot_cross_correlation(df_merged, output_dir)
    
    # 7. Summary Report
    print("\n7. Tạo summary report...")
    create_summary_report(data, df_merged, stationarity_results, output_dir)
    
    print("\n" + "=" * 60)
    print("HOÀN THÀNH!")
    print("=" * 60)
    print(f"\nTất cả visualizations đã lưu tại: {output_dir}/")
    print(f"Log file: {log_file}")
    
    logger.info("\n" + "="*60)
    logger.info("EDA completed successfully!")
    logger.info("="*60)

if __name__ == "__main__":
    main()
