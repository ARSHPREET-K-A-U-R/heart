
import torch
import numpy as np
from model import ECG1DCNN

CLASS_NAMES = ["N", "S", "V", "F", "Q"]


def load_model(checkpoint_path="cnn_integration/checkpoints/best_ecg_1dcnn.pth"):

    device = torch.device("cpu")

    model = ECG1DCNN(num_classes=5).to(device)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model, device


def predict_heartbeat(model, device, waveform, rr_features):

    waveform = np.asarray(waveform, dtype=np.float32)
    rr_features = np.asarray(rr_features, dtype=np.float32)

    if waveform.shape != (252,):
        raise ValueError("Waveform must contain exactly 252 samples.")

    if rr_features.shape != (2,):
        raise ValueError("RR features must contain exactly 2 values.")

    waveform_tensor = torch.tensor(
        waveform, dtype=torch.float32
    ).reshape(1, 1, 252).to(device)

    rr_tensor = torch.tensor(
        rr_features, dtype=torch.float32
    ).reshape(1, 2).to(device)

    with torch.no_grad():
        outputs = model(waveform_tensor, rr_tensor)
        probabilities = torch.softmax(outputs, dim=1)

        predicted_index = torch.argmax(
            probabilities, dim=1
        ).item()

    return {
        "predicted_class": CLASS_NAMES[predicted_index],
        "confidence": probabilities[0, predicted_index].item(),
        "probabilities": probabilities[0].tolist()
    }
