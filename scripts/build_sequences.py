import os
import numpy as np
import pandas as pd

PROCESSED_FILE = os.path.join("data", "processed", "btcusdt_tokens.csv")
OUT_FILE = os.path.join("data", "processed", "btcusdt_sequences.npz")

CONTEXT_WINDOW = 128  # how many past bars the model sees

# Which columns become model inputs?
TOKEN_COL = "token_id"
FEATURE_COLS = ["body_range_ratio", "range_pct", "volume_zscore", "z", "vol"]


def main():
    if not os.path.exists(PROCESSED_FILE):
        raise FileNotFoundError(f"{PROCESSED_FILE} not found. Run prep_tokens.py first.")

    df = pd.read_csv(PROCESSED_FILE)
    df = df.reset_index(drop=True)

    # Extract token IDs and feature matrix
    tokens = df[TOKEN_COL].values.astype(np.int64)
    features = df[FEATURE_COLS].values.astype(np.float32)

    num_rows = len(df)
    num_features = features.shape[1]

    sequences_tokens = []
    sequences_features = []
    labels = []

    # Sliding window over time
    # Inputs: last 128 steps, Label: next token
    for end_idx in range(CONTEXT_WINDOW, num_rows - 1):
        start_idx = end_idx - CONTEXT_WINDOW

        seq_token = tokens[start_idx:end_idx]          # shape [128]
        seq_feat = features[start_idx:end_idx, :]      # shape [128, F]
        label = tokens[end_idx]                        # token at t+1

        sequences_tokens.append(seq_token)
        sequences_features.append(seq_feat)
        labels.append(label)

    sequences_tokens = np.array(sequences_tokens, dtype=np.int64)      # [N, 128]
    sequences_features = np.array(sequences_features, dtype=np.float32)# [N, 128, F]
    labels = np.array(labels, dtype=np.int64)                          # [N]

    print("sequences_tokens shape:", sequences_tokens.shape)
    print("sequences_features shape:", sequences_features.shape)
    print("labels shape:", labels.shape)

    # Simple time-based split: 80% train, 10% val, 10% test
    N = len(labels)
    train_end = int(0.8 * N)
    val_end = int(0.9 * N)

    np.savez_compressed(
        OUT_FILE,
        tokens=sequences_tokens,
        features=sequences_features,
        labels=labels,
        train_end=train_end,
        val_end=val_end,
    )

    print(f"Saved sequences dataset to {OUT_FILE}")
    print(f"Train samples: {train_end}, Val samples: {val_end - train_end}, Test samples: {N - val_end}")


if __name__ == "__main__":
    main()
