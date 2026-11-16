
import random
import numpy as np
import torch
import torch.nn as nn

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# MODEL 1: Multi-Layer Perceptron
class MLP(nn.Module):
    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        return self.network(x)


# MODEL 2: Convolutional Neural Network
class CNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 10)
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


# MODEL 3: Attention-based Transformer
class AttentionModel(nn.Module):
    def __init__(self):
        super().__init__()

        # 28x28 -> sixteen 7x7 patches
        self.patch_projection = nn.Linear(49, 64)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=64,
            nhead=4,
            dim_feedforward=128,
            dropout=0.0,
            batch_first=True
        )

        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=2,
            enable_nested_tensor=False
        )

        self.classifier = nn.Linear(64, 10)

    def forward(self, x):
        batch_size = x.shape[0]

        # Split image into 16 patches
        patches = x.unfold(2, 7, 7).unfold(3, 7, 7)

        # (batch, 1, 4, 4, 7, 7)
        patches = patches.contiguous().reshape(
            batch_size, 16, 49
        )

        # Project each patch to 64 features
        x = self.patch_projection(patches)

        # Two Transformer encoder layers
        x = self.encoder(x)

        # Mean pooling across patches
        x = x.mean(dim=1)

        return self.classifier(x)


def get_models():
    return {
        "MLP": MLP(),
        "CNN": CNN(),
        "Attention": AttentionModel()
    }


if __name__ == "__main__":
    models = get_models()

    sample = torch.randn(2, 1, 28, 28)

    for name, model in models.items():
        model.eval()

        with torch.no_grad():
            output = model(sample)

        parameters = sum(
            p.numel() for p in model.parameters()
        )

        print(f"\n=== {name} ===")
        print("Output shape:", output.shape)
        print("Parameters:", parameters)

        assert output.shape == (2, 10)

    print("\nAll architecture checks passed!")
