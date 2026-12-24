import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    confusion_matrix
)

from dataset import INDEX_TO_CLASS


def evaluate_model(model, data_loader, device):
    model.eval()

    all_predictions = []
    all_labels = []

    with torch.no_grad():
        for waveform, rr_features, labels in data_loader:

            waveform = waveform.to(device)
            rr_features = rr_features.to(device)
            labels = labels.to(device)

            outputs = model(waveform, rr_features)

            predictions = torch.argmax(outputs, dim=1)

            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    accuracy = accuracy_score(all_labels, all_predictions)

    macro_f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    report = classification_report(
        all_labels,
        all_predictions,
        labels=[0, 1, 2, 3, 4],
        target_names=["N", "S", "V", "F", "Q"],
        zero_division=0
    )

    matrix = confusion_matrix(
        all_labels,
        all_predictions,
        labels=[0, 1, 2, 3, 4]
    )

    return accuracy, macro_f1, report, matrix


if __name__ == "__main__":
    print("Evaluation module created successfully!")
    print("Class order:", INDEX_TO_CLASS)