import numpy as np

data = np.load("data/train/waveform_train.npz")

X = data["X"]
y = data["y"]

interesting_rows = [26398, 28000, 30319]

for row in interesting_rows:

    print("\n" + "=" * 55)
    print("CENTRE ROW:", row)
    print("=" * 55)

    for i in range(row - 3, row + 4):

        print(
            f"Row: {i:5d} | "
            f"RR1: {X[i, 252]:10.4f} | "
            f"RR2: {X[i, 253]:10.4f} | "
            f"Label: {y[i]}"
        )

data.close()
