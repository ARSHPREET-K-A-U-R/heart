import os
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from dataset import ECGDataset
from model_exp5 import ECG1DCNN
from loss import calculate_class_weights
from evaluate import evaluate_model
from normalization import normalize_dataset


# Reproducibility configuration
SEED = 2027

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

generator = torch.Generator()
generator.manual_seed(SEED)

print("Random seed:", SEED)


# Select computation device
if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

print("Using device:", device)

# Load datasets
train_dataset = ECGDataset("data/train/waveform_train.npz")
validation_dataset = ECGDataset("data/validation/waveform_validation.npz")

# Load training-only normalization statistics
with np.load("results/experiment3_normalization.npz") as data:
    normalization_stats = {
        key: data[key] for key in data.files
    }

# Apply identical normalization to both datasets
train_dataset = normalize_dataset(
    train_dataset,
    normalization_stats
)

validation_dataset = normalize_dataset(
    validation_dataset,
    normalization_stats
)

# Verify tensor data types
assert train_dataset.waveform.dtype == torch.float32
assert train_dataset.rr_features.dtype == torch.float32
assert validation_dataset.waveform.dtype == torch.float32
assert validation_dataset.rr_features.dtype == torch.float32

print("Training and validation normalization successful!")



# Create data loaders
# Moderated weighted sampling
labels = train_dataset.labels

class_counts = torch.bincount(labels, minlength=5)

sampling_weights = torch.sqrt(
    class_counts.max().float() / class_counts.float()
)

sampling_weights = torch.clamp(
    sampling_weights, max=5.0
)

sample_weights = sampling_weights[labels].double()

sampler = WeightedRandomSampler(
    weights=sample_weights,
    num_samples=len(train_dataset),
    replacement=True,
    generator=generator
)

print("Class counts:", class_counts.tolist())
print("Sampling weights:", sampling_weights.tolist())

train_loader = DataLoader(
    train_dataset,
    batch_size=128,
    sampler=sampler,
    num_workers=0
)

validation_loader = DataLoader(
    validation_dataset,
    batch_size=128,
    shuffle=False,
    num_workers=0
)


print("Training samples:", len(train_dataset))
print("Validation samples:", len(validation_dataset))
print("Training batches:", len(train_loader))
print("Validation batches:", len(validation_loader))

# Initialize CNN model
model = ECG1DCNN(num_classes=5).to(device)


# Calculate class weights using training data only
class_weights = calculate_class_weights(
    "data/train/waveform_train.npz"
).to(device)


# Define loss function
criterion = nn.CrossEntropyLoss()


# Define optimizer
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)


print("\nModel initialized successfully!")
print("Model device:", device)
print("Loss function:", criterion)
print("Optimizer:", optimizer)
print("Trainable parameters:", sum(
    p.numel() for p in model.parameters() if p.requires_grad
))

# Train for one epoch
def train_one_epoch(model, data_loader, criterion, optimizer, device):

    model.train()
    running_loss = 0.0

    for waveform, rr_features, labels in data_loader:

        waveform = waveform.to(device)
        rr_features = rr_features.to(device)
        labels = labels.to(device)

        # Clear previous gradients
        optimizer.zero_grad()

        # Forward propagation
        outputs = model(waveform, rr_features)

        # Calculate loss
        loss = criterion(outputs, labels)

        # Backpropagation
        loss.backward()

        # Update model parameters
        optimizer.step()

        running_loss += loss.item()

    average_loss = running_loss / len(data_loader)

    return average_loss


# Multi-epoch training
num_epochs = 10

best_macro_f1 = -1.0
history = {
    "train_loss": [],
    "val_accuracy": [],
    "val_macro_f1": []
}

os.makedirs("results", exist_ok=True)

for epoch in range(num_epochs):

    train_loss = train_one_epoch(
        model,
        train_loader,
        criterion,
        optimizer,
        device
    )

    val_accuracy, val_macro_f1, val_report, val_matrix = evaluate_model(
        model,
        validation_loader,
        device
    )
    history["train_loss"].append(train_loss)
    history["val_accuracy"].append(val_accuracy)
    history["val_macro_f1"].append(val_macro_f1)
    np.savez(
        "results/experiment5_seed2027_history.npz",
        train_loss=history["train_loss"],
        val_accuracy=history["val_accuracy"],
        val_macro_f1=history["val_macro_f1"]
    )
    print(f"\nEpoch [{epoch + 1}/{num_epochs}]")
    print(f"Training Loss: {train_loss:.4f}")
    print(f"Validation Accuracy: {val_accuracy:.4f}")
    print(f"Validation Macro F1: {val_macro_f1:.4f}")

    # Save the best model based on validation macro F1
    if val_macro_f1 > best_macro_f1:

        best_macro_f1 = val_macro_f1

        torch.save(
            {
                "epoch": epoch + 1,
                "model_state_dict": {
                    key: value.detach().cpu()
                    for key, value in model.state_dict().items()
                },
                "val_macro_f1": best_macro_f1
            },
            "checkpoints/experiment5_seed2027_cnn.pth"
        )

        print("Best model checkpoint saved!")

print("\nTraining completed!")
print("Best Validation Macro F1:", best_macro_f1)

# Load the best saved model
checkpoint = torch.load(
    "checkpoints/experiment5_seed2027_cnn.pth",
    map_location=device
)

model.load_state_dict(checkpoint["model_state_dict"])

print("\nBest Model Evaluation")
print("---------------------")
print("Best Epoch:", checkpoint["epoch"])
print("Best Validation Macro F1:", checkpoint["val_macro_f1"])

# Evaluate the best checkpoint
val_accuracy, val_macro_f1, val_report, val_matrix = evaluate_model(
    model,
    validation_loader,
    device
)
print("\nClassification Report:")
print(val_report)

print("\nConfusion Matrix:")
print(val_matrix)
# Save training history
np.savez(
    "results/experiment5_seed2027_history.npz",
    train_loss=history["train_loss"],
    val_accuracy=history["val_accuracy"],
    val_macro_f1=history["val_macro_f1"]
)

print("\nTraining history saved successfully!")
