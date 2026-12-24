import numpy as np
import torch
from pathlib import Path


def calculate_normalization_stats(train_path):

    with np.load(train_path) as data:
        X = data["X"]

    waveform = X[:, :252]
    rr = X[:, 252:254]

    # Global waveform Z-score statistics
    waveform_mean = float(waveform.mean())
    waveform_std = float(waveform.std())

    # Robust scaling statistics for RR features
    rr_median = np.median(rr, axis=0)

    rr_q1 = np.percentile(rr, 25, axis=0)
    rr_q3 = np.percentile(rr, 75, axis=0)

    rr_iqr = rr_q3 - rr_q1

    # Prevent division by zero
    waveform_std = max(waveform_std, 1e-8)
    rr_iqr = np.maximum(rr_iqr, 1e-8)

    return {
        "waveform_mean": waveform_mean,
        "waveform_std": waveform_std,
        "rr_median": rr_median.astype(np.float32),
        "rr_iqr": rr_iqr.astype(np.float32)
    }


def normalize_dataset(dataset, stats):

    waveform_mean = float(stats["waveform_mean"])
    waveform_std = float(stats["waveform_std"])

    rr_median = torch.tensor(
        stats["rr_median"],
        dtype=torch.float32
    )

    rr_iqr = torch.tensor(
        stats["rr_iqr"],
        dtype=torch.float32
    )

    dataset.waveform = (
        dataset.waveform - waveform_mean
    ) / waveform_std

    dataset.rr_features = (
        dataset.rr_features - rr_median
    ) / rr_iqr

    return dataset


def save_normalization_stats(stats, output_path):

    Path(output_path).parent.mkdir(
        parents=True,
        exist_ok=True
    )

    np.savez(output_path, **stats)


if __name__ == "__main__":

    stats = calculate_normalization_stats(
        "data/train/waveform_train.npz"
    )

    print("\nNORMALIZATION STATISTICS")
    print("------------------------")

    for key, value in stats.items():
        print(f"{key}: {value}")

    save_normalization_stats(
        stats,
        "results/experiment3_normalization.npz"
    )

    print("\nNormalization statistics saved successfully!")
