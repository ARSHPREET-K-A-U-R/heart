import numpy as np

files = {
    "TRAINING": "data/train/waveform_train.npz",
    "VALIDATION": "data/validation/waveform_validation.npz"
}

for name, path in files.items():

    print("\n" + "=" * 50)
    print(name)
    print("=" * 50)

    data = np.load(path)
    X = data["X"]

    waveform = X[:, :252]
    rr_features = X[:, 252:]

    print("\nECG WAVEFORM FEATURES")
    print("Shape:", waveform.shape)
    print("Minimum:", waveform.min())
    print("Maximum:", waveform.max())
    print("Mean:", waveform.mean())
    print("Standard deviation:", waveform.std())

    print("\nRR INTERVAL FEATURES")
    print("Shape:", rr_features.shape)
    print("Minimum:", rr_features.min(axis=0))
    print("Maximum:", rr_features.max(axis=0))
    print("Mean:", rr_features.mean(axis=0))
    print("Standard deviation:", rr_features.std(axis=0))

    print("\nFirst heartbeat RR values:")
    print(rr_features[0])

    data.close()