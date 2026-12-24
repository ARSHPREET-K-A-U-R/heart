import numpy as np
import torch
from collections import Counter

from dataset import CLASS_TO_INDEX


def calculate_class_weights(label_path):

    data = np.load(label_path)
    labels = data["y"]
    data.close()

    counts = Counter(labels)
    total_samples = len(labels)
    num_classes = len(CLASS_TO_INDEX)

    weights = []

    for class_name in CLASS_TO_INDEX:

        class_count = counts[class_name]

        weight = np.sqrt(
            total_samples / (num_classes * class_count)
        )

        # Limit extreme class weights
        weight = min(weight, 5.0)

        weights.append(weight)

    weights = np.array(weights, dtype=np.float32)

    # Normalize weights to mean 1
    weights = weights / weights.mean()

    return torch.tensor(weights, dtype=torch.float32)


if __name__ == "__main__":

    weights = calculate_class_weights(
        "data/train/waveform_train.npz"
    )

    print("Updated class weights:\n")

    for class_name, weight in zip(CLASS_TO_INDEX, weights):
        print(f"{class_name}: {weight.item():.4f}")

    print("\nClass-weighted loss preparation successful!")