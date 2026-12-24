import numpy as np

files = {
    "TRAINING": "data/train/waveform_train.npz",
    "VALIDATION": "data/validation/waveform_validation.npz"
}

for name, path in files.items():

    print("\n" + "=" * 55)
    print(name)
    print("=" * 55)

    data = np.load(path)
    X = data["X"]
    y = data["y"]

    rr = X[:, 252:]

    for col in range(2):

        values = rr[:, col]

        print(f"\nRR Column {col + 1}")

        print("Percentiles:")
        print(np.percentile(values, [0, 25, 50, 75, 90, 95, 99, 99.9, 100]))

        unusual = np.where(values > 3)[0]

        print("Values greater than 3:", len(unusual))

        if len(unusual) > 0:
            print("\nFirst 10 unusual values:")

            for i in unusual[:10]:
                print(
                    f"Row: {i}, "
                    f"RR: {values[i]}, "
                    f"Label: {y[i]}"
                )

    data.close()