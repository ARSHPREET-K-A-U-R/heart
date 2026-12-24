import numpy as np

files = {
    "TRAINING": "data/train/waveform_train.npz",
    "VALIDATION": "data/validation/waveform_validation.npz"
}

for name, path in files.items():
    print(f"\n{'='*50}")
    print(name, "DATASET")
    print(f"{'='*50}")

    data = np.load(path)

    print("Available keys:", data.files)

    X = data["X"]
    y = data["y"]

    print("X shape:", X.shape)
    print("y shape:", y.shape)

    print("X data type:", X.dtype)
    print("y data type:", y.dtype)

    print("Missing values in X:", np.isnan(X).sum())
    print("Infinite values in X:", np.isinf(X).sum())

    print("\nLabel distribution:")
    labels, counts = np.unique(y, return_counts=True)

    for label, count in zip(labels, counts):
        print(f"Class {label}: {count}")

    data.close()