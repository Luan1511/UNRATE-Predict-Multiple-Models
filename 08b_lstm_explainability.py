"""
Script: SHAP Explainability for LSTM model
Explains the LSTM nowcasting model using SHAP (DeepExplainer/GradientExplainer)

Outputs:
- lstm_explainability/shap_values_sample.npy              (raw SHAP values for sampled sequences)
- lstm_explainability/shap_feature_importance.csv        (mean |SHAP| aggregated over time)
- lstm_explainability/shap_feature_importance_bar.png    (bar chart)
- lstm_explainability/shap_temporal_heatmap_sample_*.png (per-sample time-step heatmaps)
"""
import sys
import io
import os
import logging
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
import tensorflow as tf
from tensorflow import keras
from sklearn.preprocessing import MinMaxScaler


# Console encoding fix for Windows
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')


def setup_logging():
    log_dir = "logs"
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f"lstm_explainability_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[logging.FileHandler(log_file, encoding='utf-8'), logging.StreamHandler()],
    )
    logger = logging.getLogger(__name__)
    logger.info("=" * 60)
    logger.info("Bắt đầu LSTM Explainability (SHAP)")
    logger.info("=" * 60)
    return logger, log_file


def load_processed_data():
    """Load processed monthly data and merge like training scripts."""
    unrate = pd.read_csv("processed_data/UNRATE.csv")
    icsa = pd.read_csv("processed_data/ICSA.csv")
    payems = pd.read_csv("processed_data/PAYEMS.csv")

    unrate['date'] = pd.to_datetime(unrate['date'])
    icsa['date'] = pd.to_datetime(icsa['date'])
    payems['date'] = pd.to_datetime(payems['date'])

    # Aggregate ICSA from weekly to monthly (mean)
    icsa['year_month'] = icsa['date'].dt.to_period('M')
    icsa_m = icsa.groupby('year_month').agg({'value': 'mean'}).reset_index()
    icsa_m['date'] = icsa_m['year_month'].dt.to_timestamp()
    icsa_m = icsa_m[['date', 'value']].rename(columns={'value': 'ICSA'})

    df = unrate[['date', 'value']].rename(columns={'value': 'UNRATE'})
    df = df.merge(icsa_m, on='date', how='left')
    df = df.merge(payems[['date', 'value']].rename(columns={'value': 'PAYEMS'}), on='date', how='left')

    df = df.sort_values('date')
    df['ICSA'] = df['ICSA'].ffill().bfill()
    df['PAYEMS'] = df['PAYEMS'].ffill().bfill()

    return df


def prepare_features(df: pd.DataFrame):
    """Prepare features to match the LSTM training (original 3 features).

    Features: UNRATE, ICSA, PAYEMS (no enhancements)
    """
    feature_cols = ['UNRATE', 'ICSA', 'PAYEMS']
    return df, feature_cols


def create_sequences(data: np.ndarray, lookback: int):
    X, y = [], []
    for i in range(lookback, len(data)):
        X.append(data[i - lookback:i])
        y.append(data[i, 0])  # UNRATE is first column
    return np.array(X), np.array(y)


def load_model_and_scaler(model_dir="lstm_data"):
    model_path = os.path.join(model_dir, "lstm_model.h5")
    scaler_path = os.path.join(model_dir, "scaler.pkl")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Không tìm thấy model: {model_path}")
    if not os.path.exists(scaler_path):
        raise FileNotFoundError(f"Không tìm thấy scaler: {scaler_path}")

    model = keras.models.load_model(model_path)
    # Load scaler
    import pickle
    with open(scaler_path, 'rb') as f:
        scaler = pickle.load(f)
    return model, scaler


def compute_shap_kernel(model, background, samples):
    """Compute SHAP values using KernelExplainer (model-agnostic, slower but reliable)."""
    logger = logging.getLogger(__name__)
    
    # Flatten sequences for KernelExplainer
    bg_flat = background.reshape(background.shape[0], -1)
    samples_flat = samples.reshape(samples.shape[0], -1)
    
    logger.info(f"  Flattened background: {bg_flat.shape}, samples: {samples_flat.shape}")
    
    # Create prediction wrapper
    def predict_fn(X_flat):
        X_seq = X_flat.reshape(X_flat.shape[0], background.shape[1], background.shape[2])
        return model.predict(X_seq, verbose=0).flatten()
    
    # Use smaller background for speed (KernelExplainer is slow)
    bg_sample = bg_flat[:min(100, len(bg_flat))]
    logger.info(f"  Using {len(bg_sample)} background samples for KernelExplainer")
    
    # Create explainer
    explainer = shap.KernelExplainer(predict_fn, bg_sample)
    
    # Compute SHAP values (this will take time)
    logger.info(f"  Computing SHAP values (KernelExplainer, may take 5-10 minutes)...")
    shap_values_flat = explainer.shap_values(samples_flat, nsamples=100)
    
    # Reshape back to sequence form
    shap_values = shap_values_flat.reshape(samples.shape[0], background.shape[1], background.shape[2])
    
    return explainer, shap_values


def plot_feature_importance(shap_values, feature_names, output_dir):
    """Aggregate over time steps -> per-feature importance and plot bar chart."""
    # shap_values shape: (n_samples, lookback, n_features)
    mean_abs = np.abs(shap_values).mean(axis=(0, 1))  # per feature
    df_imp = pd.DataFrame({
        'feature': feature_names,
        'importance': mean_abs
    }).sort_values('importance', ascending=False)

    os.makedirs(output_dir, exist_ok=True)
    df_imp.to_csv(os.path.join(output_dir, 'shap_feature_importance.csv'), index=False)

    plt.figure(figsize=(10, 6))
    top = df_imp.head(12)
    plt.barh(range(len(top)), top['importance'].values)
    plt.yticks(range(len(top)), top['feature'].values)
    plt.gca().invert_yaxis()
    plt.xlabel('Mean |SHAP| over time')
    plt.title('LSTM SHAP Feature Importance (time-aggregated)')
    plt.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'shap_feature_importance_bar.png'), dpi=150, bbox_inches='tight')
    plt.close()

    return df_imp

def plot_shap_summary_lstm(shap_values, X_samples, feature_names, output_dir):
    """
    SHAP Summary Plot for LSTM (aggregate over time dimension)
    
    Since LSTM has 3D shape (samples, timesteps, features), we need to:
    1. Average SHAP values over timesteps for each feature
    2. Create summary plot showing feature importance and impact distribution
    """
    # Aggregate SHAP values over time dimension: (n_samples, lookback, n_features) -> (n_samples, n_features)
    shap_values_agg = shap_values.mean(axis=1)
    X_samples_agg = X_samples.mean(axis=1)
    
    plt.figure(figsize=(12, 8))
    shap.summary_plot(shap_values_agg, X_samples_agg, feature_names=feature_names, show=False)
    plt.title('SHAP Summary Plot - Feature Importance & Impact (LSTM)', fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    
    path = os.path.join(output_dir, 'shap_summary_plot.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    
    return path

def plot_temporal_heatmap(shap_values, feature_names, sample_idx, dates_tail, output_dir):
    """Plot heatmap for a specific sample: time-steps x features."""
    sv = shap_values[sample_idx]  # (lookback, n_features)
    plt.figure(figsize=(10, 5))
    im = plt.imshow(sv.T, aspect='auto', cmap='bwr', interpolation='nearest')
    plt.colorbar(im, label='SHAP value')
    plt.yticks(range(len(feature_names)), feature_names)
    plt.xticks(range(sv.shape[0]), range(-sv.shape[0]+1, 1))
    plt.xlabel('Time steps (months back)')
    plt.title(f'LSTM SHAP Heatmap - Sample {sample_idx}')
    plt.tight_layout()
    path = os.path.join(output_dir, f'shap_temporal_heatmap_sample_{sample_idx}.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    return path


def main():
    logger, log_file = setup_logging()
    print("=" * 60)
    print("LSTM MODEL EXPLAINABILITY - SHAP")
    print("=" * 60)

    out_dir = 'lstm_explainability'
    os.makedirs(out_dir, exist_ok=True)

    # 1) Load model + scaler
    print("\n1) Load model & scaler...")
    model, scaler = load_model_and_scaler()
    logger.info("✓ Loaded LSTM model and scaler")

    # 2) Load data and prepare features
    print("\n2) Load data & prepare features...")
    df_raw = load_processed_data()
    df_e, feat_cols = prepare_features(df_raw)
    logger.info(f"  Using features: {feat_cols}")

    # 3) Scale with loaded scaler and build sequences
    print("\n3) Scale & create sequences...")
    values = df_e[feat_cols].values
    values_scaled = scaler.transform(values)
    lookback = 12
    X_all, y_all = create_sequences(values_scaled, lookback)
    dates = df_e['date'].iloc[lookback:].values
    logger.info(f"  Sequences: {X_all.shape}, Dates: {len(dates)}")

    # 4) Choose background and samples for SHAP (keep computation reasonable)
    # KernelExplainer is slow, use smaller samples
    print("\n4) Prepare background & samples...")
    bg_size = min(100, len(X_all))
    sample_size = min(50, len(X_all))  # Reduced for KernelExplainer speed
    background = X_all[:bg_size]
    samples = X_all[-sample_size:]
    logger.info(f"  Background: {background.shape}, Samples: {samples.shape}")
    logger.info(f"  Features: {feat_cols} (original LSTM features)")
    logger.info(f"  Note: Using KernelExplainer (model-agnostic, slower but reliable)")

    # 5) Compute SHAP values
    print("\n5) Compute SHAP values (KernelExplainer - may take 5-10 minutes)...")
    print(f"    Features: {feat_cols}")
    explainer, shap_values = compute_shap_kernel(model, background, samples)
    np.save(os.path.join(out_dir, 'shap_values_sample.npy'), shap_values)
    logger.info(f"  SHAP values shape: {shap_values.shape}")

    # 6) Plot SHAP summary plot
    print("\n6) Plot SHAP summary plot...")
    summary_path = plot_shap_summary_lstm(shap_values, samples, feat_cols, out_dir)
    logger.info(f"  Saved SHAP summary plot: {summary_path}")
    print(f"  ✓ Saved: {summary_path}")

    # 7) Aggregate and plot feature importance (bar chart)
    print("\n7) Plot feature importance bar chart...")
    fi_df = plot_feature_importance(shap_values, feat_cols, out_dir)
    print("  Top features:")
    for i, row in fi_df.head(len(feat_cols)).iterrows():
        print(f"    {row['feature']}: {row['importance']:.6f}")

    # 8) Plot temporal heatmaps for a few samples
    print("\n8) Plot temporal heatmaps (3 samples)...")
    for idx in [0, len(samples)//2, len(samples)-1]:
        path = plot_temporal_heatmap(shap_values, feat_cols, idx, dates[-len(samples):], out_dir)
        logger.info(f"  Saved heatmap: {path}")

    print("\n" + "=" * 60)
    print("HOÀN THÀNH!")
    print("=" * 60)
    print(f"\nTất cả files đã lưu tại: {out_dir}/")
    print(f"Log file: {log_file}")


if __name__ == '__main__':
    main()
