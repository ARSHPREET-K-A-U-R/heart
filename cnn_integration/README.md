# ECG Arrhythmia Detection Using 1D CNN

## 1. Overview

This package contains the trained 1D CNN model for ECG heartbeat classification using the MIT-BIH Arrhythmia Database.

The model uses:
- ECG waveform: 252 samples
- RR features: 2 values
- Output: 5 AAMI heartbeat classes

## 2. Model Architecture

- Three Conv1D layers with 32, 64 and 128 filters.
- Batch Normalization and ReLU activation.
- Max Pooling and Adaptive Average Pooling.
- Separate RR feature-processing branch.
- Fully connected classification layer.
- Total trainable parameters: 46,933.

## 3. AAMI Class Mapping

| Index | Class |
|---|---|
| 0 | N |
| 1 | S |
| 2 | V |
| 3 | F |
| 4 | Q |

## 4. Package Structure

```text
cnn_integration/
├── checkpoints/
│   └── best_ecg_1dcnn.pth
├── src/
│   ├── model.py
│   ├── dataset.py
│   ├── loss.py
│   ├── evaluate.py
│   ├── train.py
│   └── predict.py
└── README.md
```

## 5. Model Input

The prediction function expects:

- `waveform`: NumPy array of shape `(252,)`
- `rr_features`: NumPy array of shape `(2,)`

The waveform scaling, RR units and RR feature ordering must match the original training dataset.

## 6. Loading the Model

Run from the project root:

```python
from predict import load_model, predict_heartbeat

model, device = load_model()
```

## 7. Making a Prediction

```python
result = predict_heartbeat(
    model,
    device,
    waveform,
    rr_features
)

print(result)
```

The function returns:
- Predicted AAMI class
- Prediction confidence
- Class probabilities

## 8. Checkpoint Information

Checkpoint: `checkpoints/best_ecg_1dcnn.pth`

- Best epoch: 6
- Validation macro F1: 0.30698
- Architecture compatibility: Verified
- Checkpoint loading: Verified on CPU

## 9. Important Notes

- This is an experimental academic model, not a clinically validated diagnostic system.
- The model uses the original dataset's preprocessing and feature conventions.
- The Random Forest model is maintained separately.
- Final evaluation on the untouched DS2 test records is pending.
- Minority-class performance requires further improvement.