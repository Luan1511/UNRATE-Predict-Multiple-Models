"""
Script để aggregate ICSA từ weekly sang monthly
Theo yêu cầu: Convert weekly unemployment claims data → monthly frequency
"""
import sys
import io
import pandas as pd
import os
import warnings
warnings.filterwarnings('ignore')

if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

def load_icsa_data(file_path="raw_data/ICSA.csv"):
    """
    Load ICSA weekly data
    """
    df = pd.read_csv(file_path)
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date')
    df = df.set_index('date')
    
    print(f"✓ Loaded ICSA data: {len(df)} weekly observations")
    print(f"  Date range: {df.index.min()} to {df.index.max()}")
    
    return df

def aggregate_to_monthly(df_weekly, method='average'):
    """
    Aggregate weekly ICSA data to monthly
    
    Args:
        df_weekly: DataFrame with weekly ICSA data
        method: 'average' hoặc 'last'
    
    Returns:
        DataFrame with monthly ICSA data
    """
    if method == 'average':
        df_monthly = df_weekly.resample('M').mean()
        print(f"\n✓ Aggregated using AVERAGE method")
        
    elif method == 'last':
        df_monthly = df_weekly.resample('M').last()
        print(f"\n✓ Aggregated using LAST method")
        
    elif method == 'sum':
        # Sum of all weeks in the month (total claims)
        df_monthly = df_weekly.resample('M').sum()
        print(f"\n✓ Aggregated using SUM method")
        
    else:
        raise ValueError(f"Unknown method: {method}")

    df_monthly = df_monthly.reset_index()
    
    print(f"  Result: {len(df_monthly)} monthly observations")
    print(f"  Date range: {df_monthly['date'].min()} to {df_monthly['date'].max()}")
    
    return df_monthly

def save_monthly_data(df_monthly, output_dir="processed_data", method='average'):
    """
    Save monthly ICSA data
    """
    os.makedirs(output_dir, exist_ok=True)
    
    output_file = os.path.join(output_dir, f"ICSA_monthly_{method}.csv")
    df_monthly.to_csv(output_file, index=False)
    
    print(f"\n✓ Saved to {output_file}")
    
    # Stats
    print(f"\n- Statistics:")
    print(f"  Mean: {df_monthly['value'].mean():.2f}")
    print(f"  Std: {df_monthly['value'].std():.2f}")
    print(f"  Min: {df_monthly['value'].min():.2f}")
    print(f"  Max: {df_monthly['value'].max():.2f}")
    print(f"  Missing values: {df_monthly['value'].isna().sum()}")

def main():
    print("="*60)
    print("AGGREGATE ICSA: WEEKLY → MONTHLY")
    print("="*60)

    df_weekly = load_icsa_data()

    methods = ['average', 'last']
    
    for method in methods:
        print(f"\n{'='*60}")
        print(f"METHOD: {method.upper()}")
        print(f"{'='*60}")
        
        df_monthly = aggregate_to_monthly(df_weekly, method=method)
        save_monthly_data(df_monthly, method=method)
    
    print("\n" + "="*60)
    print("HOÀN THÀNH!")
    print("="*60)
    print("\nĐã tạo 2 files:")
    print("  - processed_data/ICSA_monthly_average.csv")
    print("  - processed_data/ICSA_monthly_last.csv")
    print("\nRecommendation: Dùng 'average' method để giảm noise từ weekly volatility")

if __name__ == "__main__":
    main()
