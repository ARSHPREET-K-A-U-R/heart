
import torch
import torch.nn as nn


class ECG1DCNN(nn.Module):

    def __init__(self, num_classes=5):

        super(ECG1DCNN, self).__init__()

        # Branch 1: ECG waveform processing
        self.ecg_branch = nn.Sequential(

            nn.Conv1d(
                in_channels=1,
                out_channels=32,
                kernel_size=7,
                padding=3
            ),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),

            nn.Conv1d(
                in_channels=32,
                out_channels=64,
                kernel_size=5,
                padding=2
            ),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),

            nn.Conv1d(
                in_channels=64,
                out_channels=128,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm1d(128),
            nn.ReLU(),

            nn.AdaptiveAvgPool1d(3)
        )

        # Branch 2: RR interval processing
        self.rr_branch = nn.Sequential(

            nn.Linear(2, 16),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(16, 32),
            nn.ReLU()
        )

        # Combined classification branch
        self.classifier = nn.Sequential(

            nn.Linear(384 + 32, 64),
            nn.ReLU(),
            nn.Dropout(0.4),

            nn.Linear(64, num_classes)
        )

    def forward(self, waveform, rr_features):

        # Process ECG waveform
        ecg_output = self.ecg_branch(waveform)

        ecg_output = torch.flatten(
            ecg_output,
            start_dim=1
        )

        # Process RR features
        rr_output = self.rr_branch(rr_features)

        # Combine both branches
        combined = torch.cat(
            (ecg_output, rr_output),
            dim=1
        )

        # Predict five classes
        output = self.classifier(combined)

        return output


if __name__ == "__main__":

    model = ECG1DCNN(num_classes=5)

    dummy_waveform = torch.randn(8, 1, 252)
    dummy_rr = torch.randn(8, 2)

    output = model(dummy_waveform, dummy_rr)

    print("Model architecture:")
    print(model)

    print("\nInput waveform shape:", dummy_waveform.shape)
    print("Input RR shape:", dummy_rr.shape)
    print("Output shape:", output.shape)

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print("Total trainable parameters:", total_parameters)

    assert output.shape == (8, 5)

    print("\nCNN architecture working successfully!")
