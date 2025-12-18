"""
Script để xử lý và làm sạch dữ liệu
"""
import sys
import io
import pandas as pd
import numpy as np
import os
from datetime import datetime
import logging

if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

def setup_logging():
    """Cấu hình logging"""
    log_dir = "logs"
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    
    log_file = os.path.join(log_dir, f"process_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    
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
    logger.info("Bắt đầu xử lý dữ liệu")
    logger.info("="*60)
    
    return logger, log_file

def load_raw_data(data_dir="raw_data"):
    """
    Load dữ liệu raw
    
    Args:
        data_dir: Thư mục chứa dữ liệu raw
        
    Returns:
        Dictionary chứa các DataFrame
    """
    logger = logging.getLogger(__name__)
    logger.info(f"Đang load dữ liệu từ: {os.path.abspath(data_dir)}")
    
    data = {}
    
    for file_name in os.listdir(data_dir):
        if file_name.endswith(".csv"):
            series_id = file_name.replace(".csv", "")
            file_path = os.path.join(data_dir, file_name)
            df = pd.read_csv(file_path)
            df['date'] = pd.to_datetime(df['date'])
            df = df.sort_values('date')
            data[series_id] = df
            logger.info(f"✓ Load {series_id}: {len(df)} dòng, {df.shape[1]} cột | Ngày: {df['date'].min().date()} → {df['date'].max().date()}")
            print(f"✓ Đã load {series_id}: {len(df)} dòng")
    
    return data

def handle_missing_values(df, method='interpolate'):
    """
    Xử lý missing values
    
    Args:
        df: DataFrame cần xử lý
        method: Phương pháp xử lý ('interpolate', 'forward_fill', 'drop')
        
    Returns:
        DataFrame đã xử lý
    """
    logger = logging.getLogger(__name__)
    df_processed = df.copy()
    
    missing_before = df_processed['value'].isna().sum()
    
    if method == 'interpolate':
        df_processed['value'] = df_processed['value'].interpolate(method='linear')
    elif method == 'forward_fill':
        df_processed['value'] = df_processed['value'].fillna(method='ffill')
    elif method == 'drop':
        df_processed = df_processed.dropna(subset=['value'])
    
    missing_after = df_processed['value'].isna().sum()
    
    logger.info(f"  • Missing values: {missing_before} → {missing_after} (method: {method})")
    print(f"  • Missing values: {missing_before} → {missing_after}")
    
    return df_processed

def remove_outliers(df, method='iqr', threshold=1.5):
    """
    Loại bỏ hoặc xử lý outliers
    
    Args:
        df: DataFrame cần xử lý
        method: Phương pháp ('iqr', 'zscore', 'none')
        threshold: Ngưỡng cho IQR hoặc Z-score
        
    Returns:
        DataFrame đã xử lý
    """
    logger = logging.getLogger(__name__)
    df_processed = df.copy()
    
    if method == 'none':
        logger.info(f"  • Outlier detection: Disabled (method: none)")
        return df_processed
    
    elif method == 'iqr':
        Q1 = df_processed['value'].quantile(0.25)
        Q3 = df_processed['value'].quantile(0.75)
        IQR = Q3 - Q1
        
        lower_bound = Q1 - threshold * IQR
        upper_bound = Q3 + threshold * IQR
        
        outliers_count = ((df_processed['value'] < lower_bound) | 
                          (df_processed['value'] > upper_bound)).sum()

        df_processed['value'] = df_processed['value'].clip(lower=lower_bound, upper=upper_bound)
        
        logger.info(f"  • Outliers detected (IQR): {outliers_count} | Bounds: [{lower_bound:.2f}, {upper_bound:.2f}]")
        print(f"  • Outliers detected (IQR): {outliers_count}")
        
    elif method == 'zscore':
        mean = df_processed['value'].mean()
        std = df_processed['value'].std()
        
        z_scores = np.abs((df_processed['value'] - mean) / std)
        outliers_count = (z_scores > threshold).sum()
        
        # Loại bỏ outliers
        df_processed = df_processed[z_scores <= threshold]
        
        logger.info(f"  • Outliers removed (Z-score): {outliers_count} | Threshold: {threshold}")
        print(f"  • Outliers removed (Z-score): {outliers_count}")
    
    return df_processed

def add_time_features(df):
    """
    Thêm các features về thời gian
    
    Args:
        df: DataFrame
        
    Returns:
        DataFrame với time features
    """
    logger = logging.getLogger(__name__)
    df_processed = df.copy()
    
    df_processed['year'] = df_processed['date'].dt.year
    df_processed['month'] = df_processed['date'].dt.month
    df_processed['quarter'] = df_processed['date'].dt.quarter
    df_processed['day_of_year'] = df_processed['date'].dt.dayofyear
    
    # Tính toán thay đổi (change) và phần trăm thay đổi
    df_processed['value_change'] = df_processed['value'].diff()
    df_processed['value_pct_change'] = df_processed['value'].pct_change() * 100
    
    # Moving averages
    df_processed['ma_7'] = df_processed['value'].rolling(window=7, min_periods=1).mean()
    df_processed['ma_30'] = df_processed['value'].rolling(window=30, min_periods=1).mean()
    df_processed['ma_90'] = df_processed['value'].rolling(window=90, min_periods=1).mean()
    
    logger.info(f"  • Time features added: year, month, quarter, day_of_year, change, pct_change, ma_7/30/90")
    print(f"  • Đã thêm time features và moving averages")
    
    return df_processed

def normalize_data(df, method='minmax'):
    """
    Chuẩn hóa dữ liệu
    
    Args:
        df: DataFrame
        method: Phương pháp ('minmax', 'zscore')
        
    Returns:
        DataFrame với cột value_normalized
    """
    logger = logging.getLogger(__name__)
    df_processed = df.copy()
    
    if method == 'minmax':
        min_val = df_processed['value'].min()
        max_val = df_processed['value'].max()
        df_processed['value_normalized'] = (df_processed['value'] - min_val) / (max_val - min_val)
        logger.info(f"  • Normalization (MinMax): [{min_val:.2f}, {max_val:.2f}] → [0, 1]")
        print(f"  • Đã chuẩn hóa Min-Max: [{min_val:.2f}, {max_val:.2f}] → [0, 1]")
        
    elif method == 'zscore':
        mean = df_processed['value'].mean()
        std = df_processed['value'].std()
        df_processed['value_normalized'] = (df_processed['value'] - mean) / std
        logger.info(f"  • Normalization (Z-score): mean={mean:.2f}, std={std:.2f}")
        print(f"  • Đã chuẩn hóa Z-score: mean={mean:.2f}, std={std:.2f}")
    
    return df_processed

def process_series(df, series_id, config):
    """
    Xử lý một series dữ liệu
    
    Args:
        df: DataFrame
        series_id: Mã series
        config: Cấu hình xử lý
        
    Returns:
        DataFrame đã xử lý
    """
    logger = logging.getLogger(__name__)
    logger.info(f"\nXử lý {series_id} ({len(df)} dòng, {df.shape[1]} cột)")
    logger.info("-" * 60)
    print(f"\nXử lý {series_id}:")
    print("-" * 60)
    
    # 1. Handle missing values
    df_processed = handle_missing_values(df, method=config.get('missing_method', 'interpolate'))
    
    # 2. Remove outliers
    df_processed = remove_outliers(df_processed, 
                                    method=config.get('outlier_method', 'iqr'),
                                    threshold=config.get('outlier_threshold', 1.5))
    
    # 3. Add time features
    df_processed = add_time_features(df_processed)
    
    # 4. Normalize
    df_processed = normalize_data(df_processed, method=config.get('normalize_method', 'minmax'))
    
    return df_processed

def save_processed_data(data, output_dir="processed_data"):
    """
    Lưu dữ liệu đã xử lý
    
    Args:
        data: Dictionary chứa các DataFrame đã xử lý
        output_dir: Thư mục đầu ra
    """
    logger = logging.getLogger(__name__)
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        logger.info(f"Tạo thư mục: {output_dir}")
    
    for series_id, df in data.items():
        file_path = os.path.join(output_dir, f"{series_id}.csv")
        df.to_csv(file_path, index=False)
        logger.info(f"✓ Saved {series_id}: {len(df)} rows, {df.shape[1]} columns | File: {file_path}")
        print(f"✓ Đã lưu {series_id} vào {file_path}")

def main():
    """
    Hàm main
    """
    # Setup logging
    logger, log_file = setup_logging()
    
    logger.info(f"Python version: {sys.version}")
    logger.info(f"Working directory: {os.getcwd()}")
    logger.info(f"Log file: {log_file}")
    
    print("=" * 60)
    print("BẮT ĐẦU XỬ LÝ DỮ LIỆU")
    print("=" * 60)
    
    # Cấu hình xử lý
    config = {
        'missing_method': 'interpolate',  # 'interpolate', 'forward_fill', 'drop'
        'outlier_method': 'none',         # 'iqr', 'zscore', 'none'
        'outlier_threshold': 1.5,          # Threshold cho IQR hoặc Z-score
        'normalize_method': 'minmax'       # 'minmax', 'zscore'
    }
    
    # Load raw data
    raw_data = load_raw_data("raw_data")
    
    if not raw_data:
        logger.error("Không tìm thấy dữ liệu trong thư mục 'raw_data'")
        print("\n⚠️  Không tìm thấy dữ liệu trong thư mục 'raw_data'")
        print("Vui lòng chạy script 01_fetch_data.py trước")
        return
    
    logger.info(f"Loaded {len(raw_data)} series from raw_data")
    
    # Process each series
    processed_data = {}
    for series_id, df in raw_data.items():
        processed_df = process_series(df, series_id, config)
        processed_data[series_id] = processed_df
    
    # Save processed data
    print("\n" + "=" * 60)
    print("LƯU DỮ LIỆU ĐÃ XỬ LÝ")
    print("=" * 60 + "\n")
    logger.info("="*60)
    logger.info("Saving processed data")
    logger.info("="*60)
    save_processed_data(processed_data)
    
    print("\n" + "=" * 60)
    print("HOÀN THÀNH!")
    print("=" * 60)
    logger.info("="*60)
    logger.info("Processing completed successfully!")
    logger.info(f"Check log file: {log_file}")
    logger.info("="*60)

if __name__ == "__main__":
    main()
