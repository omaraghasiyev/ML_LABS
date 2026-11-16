
import pandas as pd
from pathlib import Path

RESULTS = Path(__file__).resolve().parent.parent / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

# MLP: First Linear layer, 784 -> 256
mlp_linear = 2 * 784 * 256

# CNN: First Conv2d layer
# Kernel 3x3, input channels 1, output channels 16
# Output spatial dimensions 28x28
cnn_conv = 2 * 3 * 3 * 1 * 16 * 28 * 28

# Attention: First encoder layer Q, K, V projections
seq = 16
d_model = 64
attention_qkv = 2 * seq * d_model * 3 * d_model

# Attention: QK^T score calculation
attention_scores = 2 * seq * seq * d_model

rows = [
    {
        "architecture": "MLP",
        "layer": "Linear 784->256",
        "manual_flops": mlp_linear
    },
    {
        "architecture": "CNN",
        "layer": "Conv2d 1->16, kernel=3, output=28x28",
        "manual_flops": cnn_conv
    },
    {
        "architecture": "Attention",
        "layer": "QKV projections (one encoder layer)",
        "manual_flops": attention_qkv
    },
    {
        "architecture": "Attention",
        "layer": "Attention scores (one encoder layer)",
        "manual_flops": attention_scores
    }
]

df = pd.DataFrame(rows)

df.to_csv(
    RESULTS / "manual_flops.csv",
    index=False
)

print("\n=== MANUAL FLOPs ===")
print(df.to_string(index=False))
print("\nSaved manual_flops.csv")
