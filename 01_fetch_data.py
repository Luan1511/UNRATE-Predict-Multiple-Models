"""
lấy dữ liệu từ FRED API và lưu thành CSV
"""
import sys
import io
import requests
import pandas as pd
import os
from datetime import datetime

if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

FRED_API_KEY = "5e85df3150adc4978fe686166efa6fcf"

SERIES_IDS = {
    "UNRATE": "Unemployment Rate",
    "PAYEMS": "All Employees, Total Nonfarm",
    "ICSA": "Initial Claims"
}

def fetch_fred_data(series_id, api_key, start_date="2000-01-01", end_date=None):
    """
    Lấy dữ liệu từ FRED API
    
    Args:
        series_id: Mã series (VD: UNRATE, PAYEMS, ICSA)
        api_key: API key của FRED
        start_date: Ngày bắt đầu (YYYY-MM-DD), mặc định 2000-01-01
        end_date: Ngày kết thúc (YYYY-MM-DD), mặc định hôm nay
        
    Returns:
        DataFrame chứa dữ liệu
    """
    if end_date is None:
        end_date = datetime.now().strftime("%Y-%m-%d")
    
    url = f"https://api.stlouisfed.org/fred/series/observations"
    params = {
        "series_id": series_id,
        "api_key": api_key,
        "file_type": "json",
        "observation_start": start_date,
        "observation_end": end_date
    }
    
    print(f"Đang lấy dữ liệu cho {series_id} từ {start_date} đến {end_date}...")
    response = requests.get(url, params=params)
    
    if response.status_code == 200:
        data = response.json()
        observations = data.get("observations", [])
        
        # Chuyển đổi sang DataFrame
        df = pd.DataFrame(observations)
        df = df[["date", "value"]]
        
        # Xử lý giá trị "."
        df["value"] = pd.to_numeric(df["value"], errors="coerce")
        
        print(f"✓ Đã lấy {len(df)} dòng dữ liệu cho {series_id}")
        return df
    else:
        print(f"✗ Lỗi khi lấy dữ liệu: {response.status_code}")
        return None

def save_to_csv(df, series_id, output_dir="raw_data"):
    """
    Lưu DataFrame vào file CSV
    
    Args:
        df: DataFrame cần lưu
        series_id: Mã series
        output_dir: Thư mục đầu ra
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    file_path = os.path.join(output_dir, f"{series_id}.csv")
    df.to_csv(file_path, index=False)
    print(f"✓ Đã lưu vào {file_path}")

def main():
    """
    Hàm main để lấy tất cả dữ liệu từ 2000-01-01 đến hiện tại
    """
    print("=" * 60)
    print("BẮT ĐẦU LẤY DỮ LIỆU TỪ FRED API")
    print("=" * 60)
    
    if FRED_API_KEY == "YOUR_FRED_API_KEY_HERE":
        print("\n⚠️  CẢNH BÁO: Bạn cần thay thế FRED_API_KEY bằng API key thực!")
        print("Đăng ký miễn phí tại: https://fred.stlouisfed.org/docs/api/api_key.html")
        return
    
    # Lấy dữ liệu từ 2000-01-01 đến hôm nay
    start_date = "2000-01-01"
    end_date = datetime.now().strftime("%Y-%m-%d")
    
    print(f"\nKhoảng thời gian: {start_date} đến {end_date}\n")
    
    for series_id, description in SERIES_IDS.items():
        print(f"{description} ({series_id})")
        print("-" * 60)
        
        df = fetch_fred_data(series_id, FRED_API_KEY, start_date=start_date, end_date=end_date)
        
        if df is not None:
            save_to_csv(df, series_id)
    
    print("\n" + "=" * 60)
    print("HOÀN THÀNH!")
    print("=" * 60)

if __name__ == "__main__":
    main()
