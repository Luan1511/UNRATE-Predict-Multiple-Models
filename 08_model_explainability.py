"""
Script Model Explainability với SHAP
Phân tích tính giải thích (explainability) cho các models
Sử dụng SHAP (SHapley Additive exPlanations)
"""
import sys
import io
import pandas as pd
import numpy as np
import os
from datetime import datetime
import pickle
import logging
import lightgbm as lgb
import shap
import matplotlib.pyplot as plt
import seaborn as sns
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
    
    log_file = os.path.join(log_dir, f"explainability_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    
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
    logger.info("Bắt đầu Model Explainability Analysis")
    logger.info("="*60)
    
    return logger, log_file

def create_features_from_raw(df, lags=[1, 2, 3, 6, 12]):
    """
    Tạo features GIỐNG HỆT như trong 06_lightgbm_model.py
    """
    df = df.copy()
    df = df.sort_values('date').reset_index(drop=True)
    
    # Time features
    df['month'] = df['date'].dt.month
    df['quarter'] = df['date'].dt.quarter
    
    # Lags cho UNRATE
    for lag in lags:
        df[f'UNRATE_lag{lag}'] = df['UNRATE'].shift(lag)
    
    # Lags cho ICSA
    for lag in lags:
        df[f'ICSA_lag{lag}'] = df['ICSA'].shift(lag)
    
    # Lags cho PAYEMS
    for lag in lags:
        df[f'PAYEMS_lag{lag}'] = df['PAYEMS'].shift(lag)
    
    # Growth rates
    df['UNRATE_growth'] = df['UNRATE'].pct_change()
    df['ICSA_growth'] = df['ICSA'].pct_change()
    df['PAYEMS_growth'] = df['PAYEMS'].pct_change()
    
    # Moving averages (3-month)
    df['UNRATE_ma3'] = df['UNRATE'].rolling(window=3, min_periods=1).mean()
    df['ICSA_ma3'] = df['ICSA'].rolling(window=3, min_periods=1).mean()
    df['PAYEMS_ma3'] = df['PAYEMS'].rolling(window=3, min_periods=1).mean()
    
    # Interaction features
    df['ICSA_PAYEMS_ratio'] = df['ICSA'] / (df['PAYEMS'] / 1000)
    
    return df

def load_lightgbm_model_and_data():
    """Load LightGBM model và data"""
    logger = logging.getLogger(__name__)
    logger.info("\nLoading LightGBM model and data...")
    
    # Load model
    model = lgb.Booster(model_file='lightgbm_data/lightgbm_model.txt')
    logger.info("✓ Loaded LightGBM model")
    
    # Get feature names from trained model
    feature_names = model.feature_name()
    logger.info(f"✓ Model has {len(feature_names)} features")
    
    # Load data
    unrate = pd.read_csv("processed_data/UNRATE.csv")
    icsa = pd.read_csv("processed_data/ICSA.csv")
    payems = pd.read_csv("processed_data/PAYEMS.csv")
    
    # Convert dates
    unrate['date'] = pd.to_datetime(unrate['date'])
    icsa['date'] = pd.to_datetime(icsa['date'])
    payems['date'] = pd.to_datetime(payems['date'])
    
    # Aggregate ICSA to monthly
    icsa['year_month'] = icsa['date'].dt.to_period('M')
    icsa_monthly = icsa.groupby('year_month').agg({'value': 'mean'}).reset_index()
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
    
    logger.info(f"✓ Loaded and merged data: {len(df)} months")
    
    return model, df, feature_names



def analyze_shap_values(model, X, feature_names, output_dir="explainability_results"):
    """
    Phân tích SHAP values
    
    SHAP giải thích:
    - Feature importance: Tầm quan trọng của từng feature
    - Dependence plots: Quan hệ giữa feature và prediction
    - Waterfall: Giải thích từng prediction cụ thể
    """
    logger = logging.getLogger(__name__)
    logger.info("\nAnalyzing SHAP values...")
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # Create SHAP explainer
    logger.info("  Creating SHAP explainer (TreeExplainer for LightGBM)...")
    explainer = shap.TreeExplainer(model)
    
    # Calculate SHAP values
    logger.info(f"  Calculating SHAP values for {len(X)} samples...")
    shap_values = explainer.shap_values(X)
    
    logger.info(f"  SHAP values shape: {shap_values.shape}")
    
    # Save SHAP values
    shap_df = pd.DataFrame(shap_values, columns=feature_names)
    shap_path = os.path.join(output_dir, "shap_values.csv")
    shap_df.to_csv(shap_path, index=False)
    logger.info(f"✓ Saved SHAP values: {shap_path}")
    
    return explainer, shap_values

def plot_shap_summary(shap_values, X, feature_names, output_dir="explainability_results"):
    """
    SHAP Summary Plot
    
    Hiển thị:
    - Feature importance dựa trên SHAP values
    - Distribution của SHAP values cho mỗi feature
    - Impact của feature values (red = high, blue = low)
    """
    logger = logging.getLogger(__name__)
    logger.info("\nCreating SHAP summary plot...")
    
    plt.figure(figsize=(12, 8))
    shap.summary_plot(shap_values, X, feature_names=feature_names, show=False)
    plt.title('SHAP Summary Plot - Feature Importance & Impact', fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    
    plot_path = os.path.join(output_dir, "shap_summary_plot.png")
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    logger.info(f"✓ Saved SHAP summary plot: {plot_path}")
    print(f"✓ Saved: {plot_path}")

def plot_shap_bar(shap_values, feature_names, output_dir="explainability_results"):
    """
    SHAP Bar Plot
    
    Hiển thị mean absolute SHAP values (feature importance)
    """
    logger = logging.getLogger(__name__)
    logger.info("\nCreating SHAP bar plot...")
    
    # Calculate mean absolute SHAP values
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    shap_importance = pd.DataFrame({
        'feature': feature_names,
        'importance': mean_abs_shap
    }).sort_values('importance', ascending=False)
    
    # Save to CSV
    importance_path = os.path.join(output_dir, "shap_feature_importance.csv")
    shap_importance.to_csv(importance_path, index=False)
    logger.info(f"✓ Saved SHAP importance: {importance_path}")
    
    # Plot top 20
    plt.figure(figsize=(10, 10))
    top_features = shap_importance.head(20)
    plt.barh(range(len(top_features)), top_features['importance'].values)
    plt.yticks(range(len(top_features)), top_features['feature'].values)
    plt.xlabel('Mean |SHAP Value| (Average Impact on Model Output)', fontsize=11)
    plt.title('Top 20 Features by SHAP Importance', fontsize=14, fontweight='bold')
    plt.gca().invert_yaxis()
    plt.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    
    plot_path = os.path.join(output_dir, "shap_bar_plot.png")
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    logger.info(f"✓ Saved SHAP bar plot: {plot_path}")
    print(f"✓ Saved: {plot_path}")
    
    # Print top 10
    print(f"\nTop 10 Features by SHAP Importance:")
    for idx, row in top_features.head(10).iterrows():
        print(f"  {row['feature']}: {row['importance']:.4f}")
    
    return shap_importance

def plot_shap_dependence(shap_values, X, feature_names, top_features, output_dir="explainability_results"):
    """
    SHAP Dependence Plots
    
    Hiển thị quan hệ giữa feature value và SHAP value
    Interaction với feature khác được highlight bằng màu
    """
    logger = logging.getLogger(__name__)
    logger.info("\nCreating SHAP dependence plots for top 5 features...")
    
    # Create dependence plots for top 5 features
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()
    
    for idx, feature in enumerate(top_features[:6]):
        if idx >= len(axes):
            break
        
        ax = axes[idx]
        
        # Find feature index
        feature_idx = feature_names.index(feature)
        
        # Create dependence plot
        shap.dependence_plot(
            feature_idx,
            shap_values,
            X,
            feature_names=feature_names,
            show=False,
            ax=ax
        )
        
        ax.set_title(f'{feature}', fontsize=12, fontweight='bold')
    
    # Hide unused subplots
    for idx in range(len(top_features[:6]), len(axes)):
        axes[idx].axis('off')
    
    plt.suptitle('SHAP Dependence Plots - Top 6 Features', fontsize=14, fontweight='bold', y=0.995)
    plt.tight_layout()
    
    plot_path = os.path.join(output_dir, "shap_dependence_plots.png")
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    logger.info(f"✓ Saved SHAP dependence plots: {plot_path}")
    print(f"✓ Saved: {plot_path}")

def plot_shap_waterfall(explainer, shap_values, X, feature_names, indices=[0, 10, 20], output_dir="explainability_results"):
    """
    SHAP Waterfall Plots
    
    Giải thích chi tiết từng prediction cụ thể
    Hiển thị cách mỗi feature đóng góp vào prediction
    """
    logger = logging.getLogger(__name__)
    logger.info(f"\nCreating SHAP waterfall plots for {len(indices)} samples...")
    
    for idx in indices:
        if idx >= len(shap_values):
            continue
        
        plt.figure(figsize=(12, 6))
        
        # Create Explanation object for waterfall plot
        shap_explanation = shap.Explanation(
            values=shap_values[idx],
            base_values=explainer.expected_value,
            data=X[idx],
            feature_names=feature_names
        )
        
        shap.waterfall_plot(shap_explanation, show=False)
        plt.title(f'SHAP Waterfall Plot - Sample {idx}', fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        plot_path = os.path.join(output_dir, f"shap_waterfall_sample_{idx}.png")
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        logger.info(f"  ✓ Saved waterfall plot for sample {idx}")
    
    print(f"✓ Saved {len(indices)} waterfall plots")

def plot_shap_force(explainer, shap_values, X, feature_names, indices=[0, 10, 20], output_dir="explainability_results"):
    """
    SHAP Force Plots
    
    Visualization dạng horizontal bar hiển thị:
    - Base value (expected value)
    - Features pushing prediction higher (red)
    - Features pushing prediction lower (blue)
    """
    logger = logging.getLogger(__name__)
    logger.info(f"\nCreating SHAP force plots for {len(indices)} samples...")
    
    for idx in indices:
        if idx >= len(shap_values):
            continue
        
        # Create force plot
        shap_explanation = shap.Explanation(
            values=shap_values[idx],
            base_values=explainer.expected_value,
            data=X[idx],
            feature_names=feature_names
        )
        
        # Save as matplotlib figure
        plt.figure(figsize=(16, 3))
        shap.plots.waterfall(shap_explanation, max_display=15, show=False)
        plt.title(f'SHAP Force Plot - Sample {idx}', fontsize=12, fontweight='bold')
        plt.tight_layout()
        
        plot_path = os.path.join(output_dir, f"shap_force_sample_{idx}.png")
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        logger.info(f"  ✓ Saved force plot for sample {idx}")
    
    print(f"✓ Saved {len(indices)} force plots")

def create_explainability_report(shap_importance, output_dir="explainability_results"):
    """Tạo báo cáo explainability"""
    logger = logging.getLogger(__name__)
    logger.info("\nCreating explainability report...")
    
    report = []
    report.append("="*80)
    report.append("MODEL EXPLAINABILITY REPORT - SHAP ANALYSIS")
    report.append("="*80)
    report.append(f"\nGenerated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    report.append("\n" + "="*80)
    report.append("WHAT IS SHAP?")
    report.append("="*80)
    report.append("\nSHAP (SHapley Additive exPlanations):")
    report.append("  - Unified approach to explain model predictions")
    report.append("  - Based on Shapley values from game theory")
    report.append("  - Shows how each feature contributes to prediction")
    report.append("  - Works for any machine learning model")
    
    report.append("\n" + "="*80)
    report.append("TOP 20 FEATURES BY SHAP IMPORTANCE")
    report.append("="*80)
    report.append("\n(Mean |SHAP Value| = Average Impact on Model Output)")
    
    for idx, row in shap_importance.head(20).iterrows():
        report.append(f"  {idx+1}. {row['feature']}: {row['importance']:.6f}")
    
    report.append("\n" + "="*80)
    report.append("INTERPRETATION GUIDE")
    report.append("="*80)
    report.append("\n1. SHAP Summary Plot:")
    report.append("   - X-axis: SHAP value (impact on prediction)")
    report.append("   - Y-axis: Features ranked by importance")
    report.append("   - Color: Feature value (red=high, blue=low)")
    report.append("   - Dot distribution shows impact variability")
    
    report.append("\n2. SHAP Dependence Plots:")
    report.append("   - X-axis: Feature value")
    report.append("   - Y-axis: SHAP value for that feature")
    report.append("   - Shows relationship between feature and prediction")
    report.append("   - Color: Interaction with another feature")
    
    report.append("\n3. SHAP Waterfall Plots:")
    report.append("   - Shows step-by-step contribution of each feature")
    report.append("   - Starts from base value (expected output)")
    report.append("   - Each bar shows feature's push (positive/negative)")
    report.append("   - Ends at final prediction")
    
    report.append("\n4. SHAP Bar Plot:")
    report.append("   - Simple ranking of feature importance")
    report.append("   - Based on mean absolute SHAP values")
    report.append("   - Higher = more important on average")
    
    report.append("\n" + "="*80)
    report.append("KEY INSIGHTS")
    report.append("="*80)
    
    top5 = shap_importance.head(5)['feature'].tolist()
    report.append(f"\nTop 5 Most Important Features:")
    for i, feat in enumerate(top5, 1):
        report.append(f"  {i}. {feat}")
    
    report.append("\n• These features have the strongest impact on UNRATE predictions")
    report.append("• SHAP values explain both magnitude and direction of impact")
    report.append("• Red dots in summary plot = high feature values")
    report.append("• Blue dots in summary plot = low feature values")
    report.append("• Dependence plots reveal non-linear relationships")
    
    report.append("\n" + "="*80)
    report.append("END OF REPORT")
    report.append("="*80)
    
    report_text = "\n".join(report)
    
    # Save report
    report_path = os.path.join(output_dir, "explainability_report.txt")
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report_text)
    
    logger.info(f"✓ Saved explainability report: {report_path}")
    print(f"✓ Saved: {report_path}")

def main():
    """Hàm main"""
    logger, log_file = setup_logging()
    
    print("=" * 60)
    print("MODEL EXPLAINABILITY ANALYSIS - SHAP")
    print("=" * 60)
    
    output_dir = "explainability_results"
    
    try:
        # 1. Load model and data
        print("\n1. Load LightGBM model và data...")
        model, df, feature_names = load_lightgbm_model_and_data()
        
        # 2. Create features (EXACTLY like training)
        print("\n2. Tạo features...")
        df_features = create_features_from_raw(df, lags=[1, 2, 3, 6, 12])
        
        # 3. Prepare data - use EXACT features from model
        print("\n3. Chuẩn bị dữ liệu...")
        logger = logging.getLogger(__name__)
        logger.info(f"  Model expects {len(feature_names)} features")
        
        # Check if all features exist
        missing_features = [f for f in feature_names if f not in df_features.columns]
        if missing_features:
            logger.warning(f"  Missing features: {missing_features}")
            raise ValueError(f"Missing {len(missing_features)} features")
        
        # Select ONLY the features that model was trained on
        df_clean = df_features.iloc[12:].copy()  # Remove first 12 rows with NaN
        X = df_clean[feature_names].fillna(method='ffill').fillna(method='bfill').fillna(0).values
        
        logger.info(f"  Data shape: {X.shape}")
        logger.info(f"  Features: {len(feature_names)}")
        
        print(f"  Data: {X.shape[0]} samples, {X.shape[1]} features")
        
        # 4. Analyze SHAP values
        print("\n4. Phân tích SHAP values...")
        explainer, shap_values = analyze_shap_values(model, X, feature_names, output_dir)
        
        # 5. Create visualizations
        print("\n5. Tạo visualizations...")
        
        print("\n  5a. SHAP summary plot...")
        plot_shap_summary(shap_values, X, feature_names, output_dir)
        
        print("\n  5b. SHAP bar plot...")
        shap_importance = plot_shap_bar(shap_values, feature_names, output_dir)
        
        print("\n  5c. SHAP dependence plots...")
        top_features = shap_importance.head(6)['feature'].tolist()
        plot_shap_dependence(shap_values, X, feature_names, top_features, output_dir)
        
        print("\n  5d. SHAP waterfall plots (3 samples)...")
        sample_indices = [0, len(X)//2, len(X)-1]  # First, middle, last
        plot_shap_waterfall(explainer, shap_values, X, feature_names, sample_indices, output_dir)
        
        # 6. Create report
        print("\n6. Tạo báo cáo...")
        create_explainability_report(shap_importance, output_dir)
        
        print("\n" + "=" * 60)
        print("HOÀN THÀNH!")
        print("=" * 60)
        print(f"\nTất cả files đã lưu tại: {output_dir}/")
        print(f"Log file: {log_file}")
        
        logger.info("\n" + "="*60)
        logger.info("Explainability analysis completed successfully!")
        logger.info("="*60)
        
    except Exception as e:
        logger.error(f"\nError: {str(e)}")
        print(f"\n❌ Error: {str(e)}")
        print("\nĐảm bảo bạn đã:")
        print("  1. Train LightGBM model (python 06_lightgbm_model.py)")
        print("  2. Install SHAP package (pip install shap)")
        raise

if __name__ == "__main__":
    main()
