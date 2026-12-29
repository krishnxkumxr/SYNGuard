"""
Visualization module for satellite clock synchronization.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import data_gen
from scipy.stats import gaussian_kde

# Set style
try:
    plt.style.use('seaborn-v0_8-whitegrid')
except OSError:
    pass

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(BASE_DIR, 'results')
DATA_DIR = os.path.join(BASE_DIR, 'data')

os.makedirs(RESULTS_DIR, exist_ok=True)

def plot_clock_bias():
    """Plot GNSS Clock Bias vs Time."""
    t, true_bias = data_gen.generate_ground_truth(n_epochs=1000)
    gnss_meas = data_gen.generate_gnss_measurement(true_bias)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(t, true_bias, label='True Bias', color='blue', linewidth=2)
    ax.scatter(t, gnss_meas, label='GNSS Measurement', color='red', alpha=0.5, s=10)
    ax.set_title('GNSS Clock Bias vs Time')
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Clock Bias (ns)')
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, 'clock_bias_vs_time.png'))
    plt.close(fig)
    print(f"Saved {os.path.join(RESULTS_DIR, 'clock_bias_vs_time.png')}")

def plot_clock_drift():
    """Plot Clock Drift vs Time."""
    t, true_bias = data_gen.generate_ground_truth(n_epochs=1000)
    # Drift is numerical derivative of bias
    drift = np.gradient(true_bias, t)
    
    # Rolling mean
    window = 20
    rolling_drift = pd.Series(drift).rolling(window=window, center=True).mean()
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(t, drift, label='Instantaneous Drift', color='gray', alpha=0.6)
    ax.plot(t, rolling_drift, label=f'Rolling Mean (w={window})', color='orange', linewidth=2)
    ax.set_title('Clock Drift vs Time')
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Drift (ns/s)')
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, 'clock_drift_vs_time.png'))
    plt.close(fig)
    print(f"Saved {os.path.join(RESULTS_DIR, 'clock_drift_vs_time.png')}")

def plot_missing_values():
    """Plot Missing-Value Analysis."""
    rinex_path = os.path.join(DATA_DIR, 'processed', 'rinex_snapshots_clean.csv')
    orbit_path = os.path.join(DATA_DIR, 'processed', 'g01_orbit_clean.csv')
    
    try:
        df_rinex = pd.read_csv(rinex_path)
        df_orbit = pd.read_csv(orbit_path)
    except FileNotFoundError as e:
        print(f"Warning: Could not load data for missing value analysis: {e}. Skipping plot.")
        return

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # Bar charts
    rinex_nulls = df_rinex.isnull().sum()
    orbit_nulls = df_orbit.isnull().sum()
    
    axes[0, 0].barh(rinex_nulls.index.astype(str), rinex_nulls.values)
    axes[0, 0].set_title('Missing Values in RINEX')
    axes[0, 0].set_xlabel('Count')
    
    axes[0, 1].barh(orbit_nulls.index.astype(str), orbit_nulls.values)
    axes[0, 1].set_title('Missing Values in Orbit Data')
    axes[0, 1].set_xlabel('Count')
    
    # Heatmaps
    im1 = axes[1, 0].imshow(df_rinex.head(500).isnull(), aspect='auto', cmap='binary', interpolation='none')
    axes[1, 0].set_title('Null Positions in RINEX (First 500 rows)')
    axes[1, 0].set_ylabel('Row Index')
    axes[1, 0].set_xlabel('Column Index')
    
    im2 = axes[1, 1].imshow(df_orbit.head(500).isnull(), aspect='auto', cmap='binary', interpolation='none')
    axes[1, 1].set_title('Null Positions in Orbit Data (First 500 rows)')
    axes[1, 1].set_ylabel('Row Index')
    axes[1, 1].set_xlabel('Column Index')
    
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, 'missing_value_analysis.png'))
    plt.close(fig)
    print(f"Saved {os.path.join(RESULTS_DIR, 'missing_value_analysis.png')}")

def plot_measurements():
    """Plot Measurement Distribution and Correlation."""
    rinex_path = os.path.join(DATA_DIR, 'processed', 'rinex_snapshots_clean.csv')
    try:
        df_rinex = pd.read_csv(rinex_path)
    except FileNotFoundError as e:
        print(f"Warning: Could not load data for measurement distribution: {e}. Skipping plot.")
        return

    cols = ['C1C_1', 'L1C_1', 'D1C_1', 'S1C_1']
    
    # Check if columns exist
    cols_to_plot = [c for c in cols if c in df_rinex.columns]
    
    if len(cols_to_plot) == 4:
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        axes = axes.flatten()
        
        for i, col in enumerate(cols_to_plot):
            data = df_rinex[col].dropna()
            
            # Histogram
            axes[i].hist(data, bins=30, density=True, alpha=0.5, color='blue', label='Histogram')
            
            # KDE
            if len(data) > 1:
                kde = gaussian_kde(data)
                x = np.linspace(data.min(), data.max(), 100)
                axes[i].plot(x, kde(x), color='red', linewidth=2, label='KDE')
                
            axes[i].set_title(f'Distribution of {col}')
            axes[i].set_xlabel('Value')
            axes[i].set_ylabel('Density')
            axes[i].legend()
            
        fig.tight_layout()
        fig.savefig(os.path.join(RESULTS_DIR, 'measurement_distribution.png'))
        plt.close(fig)
        print(f"Saved {os.path.join(RESULTS_DIR, 'measurement_distribution.png')}")
    else:
        print("Warning: Missing required columns for measurement distribution. Skipping.")

    # Correlation Heatmap
    num_cols = df_rinex.select_dtypes(include=[np.number]).columns
    # Attempt to take first 16 numeric columns ignoring identifiers
    obs_cols = [c for c in num_cols if not c.lower().endswith('id')][:16]
    
    if len(obs_cols) > 0:
        corr = df_rinex[obs_cols].corr()
        
        fig, ax = plt.subplots(figsize=(10, 8))
        im = ax.imshow(corr, cmap='coolwarm', vmin=-1, vmax=1)
        fig.colorbar(im, ax=ax)
        
        ax.set_xticks(np.arange(len(obs_cols)))
        ax.set_yticks(np.arange(len(obs_cols)))
        ax.set_xticklabels(obs_cols, rotation=45, ha='right')
        ax.set_yticklabels(obs_cols)
        
        # Annotate
        for i in range(len(obs_cols)):
            for j in range(len(obs_cols)):
                text = ax.text(j, i, f"{corr.iloc[i, j]:.1f}",
                               ha="center", va="center", color="w", fontsize=6)
        
        ax.set_title('Observable Correlation')
        fig.tight_layout()
        fig.savefig(os.path.join(RESULTS_DIR, 'observable_correlation.png'))
        plt.close(fig)
        print(f"Saved {os.path.join(RESULTS_DIR, 'observable_correlation.png')}")


def main():
    """Run all plotting functions."""
    plot_clock_bias()
    plot_clock_drift()
    plot_missing_values()
    plot_measurements()

if __name__ == '__main__':
    main()
