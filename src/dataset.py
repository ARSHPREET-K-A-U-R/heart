
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


# Fixed class mapping for the project
CLASS_TO_INDEX = {
    "N": 0,
    "S": 1,
    "V": 2,
    "F": 3,
    "Q": 4
}

INDEX_TO_CLASS = {
    value: key for key, value in CLASS_TO_INDEX.items()
}


class ECGDataset(Dataset):

    def __init__(self, file_path):

        data = np.load(file_path)

        X = data["X"]
        y = data["y"]

        data.close()

        # Separate waveform and RR features
        self.waveform = torch.tensor(
            X[:, :252],
            dtype=torch.float32
        ).unsqueeze(1)

        self.rr_features = torch.tensor(
            X[:, 252:254],
            dtype=torch.float32
        )

        # Convert string labels into integer labels
        self.labels = torch.tensor(
            [CLASS_TO_INDEX[label] for label in y],
            dtype=torch.long
        )

        # Basic shape verification
        assert self.waveform.shape[1:] == (1, 252)
        assert self.rr_features.shape[1:] == (2,)
        assert len(self.waveform) == len(self.labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):

        return (
            self.waveform[index],
            self.rr_features[index],
            self.labels[index]
        )


if __name__ == "__main__":

    train_dataset = ECGDataset(
        "data/train/waveform_train.npz"
    )

    validation_dataset = ECGDataset(
        "data/validation/waveform_validation.npz"
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=128,
        shuffle=True,
        num_workers=0
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=128,
        shuffle=False,
        num_workers=0
    )

    print("\nDATASET VERIFICATION")
    print("----------------------------")

    print("Training samples:", len(train_dataset))
    print("Validation samples:", len(validation_dataset))

    waveform, rr, labels = next(iter(train_loader))

    print("\nTRAINING BATCH")
    print("Waveform shape:", waveform.shape)
    print("RR shape:", rr.shape)
    print("Labels shape:", labels.shape)

    print("\nLabel mapping:", CLASS_TO_INDEX)

    print("\nDataset loader working successfully!")
