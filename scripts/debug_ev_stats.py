import os
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

# Make sure we can import from project root
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.append(ROOT)

from models.transformer_model import TimeSeriesTransformer

# -----------------------------
# CONFIG
# -----------------------------
SEQ_FILE = os.path.join("data", "processed", "btcusdt_sequences.npz")
PROC_FILE = os.path.join("data", "processed", "btcusdt_tokens.csv")
Z_BOUNDS_FILE = os.path.join("data", "processed", "btcusdt_tokens_z_bounds.csv")
CHECKPOINT = os.path.join("models", "checkpoints", "best_model_full.pt")

CONTEXT_WINDOW = 128


def load_z_midpoints(df_proc, z_bounds_df):
    """
    Compute representative z-midpoints for each token bucket.
    Buckets: (-inf, b0], (b0,b1], ..., (b8,b9], (b9,+inf)
    """
    z_vals = df_proc["z"].values
    z_min = float(z_vals.min())
    z_max = float(z_vals.max())
    bounds = z_bounds_df["z_bound"].values

    mids = []
    # First bucket: (-inf, b0]
    mids.append((z_min + bounds[0]) / 2.0)
    # Middle buckets
    for i in range(1, len(bounds)):
        mids.append((bounds[i - 1] + bounds[i]) / 2.0)
    # Last bucket: (b9, +inf)
    mids.append((bounds[-1] + z_max) / 2.0)

    return np.array(mids, dtype=np.float32)  # shape [11]


def entropy_from_probs(probs: np.ndarray) -> float:
    """
    Shannon entropy in nats for a probability vector.
    probs: shape [11], assumed to sum to 1.
    """
    p = probs[probs > 0]
    return float(-(p * np.log(p)).sum())


def main():
    # -----------------------------
    # 1. Load processed df (for realized returns & vol)
    # -----------------------------
    if not os.path.exists(PROC_FILE):
        raise FileNotFoundError(f"{PROC_FILE} not found. Run prep_tokens.py first.")
    df_proc = pd.read_csv(PROC_FILE).reset_index(drop=True)

    # -----------------------------
    # 2. Load sequences (for model inputs)
    # -----------------------------
    if not os.path.exists(SEQ_FILE):
        raise FileNotFoundError(f"{SEQ_FILE} not found. Run build_sequences.py first.")
    data = np.load(SEQ_FILE)
    tokens = data["tokens"]      # [N, 128]
    features = data["features"]  # [N, 128, 5]
    labels = data["labels"]      # [N]
    train_end = int(data["train_end"])
    val_end = int(data["val_end"])

    N_total = len(labels)
    test_start = val_end
    test_end = N_total

    print(f"Total seq samples: {N_total}")
    print(f"Test range (seq indices): {test_start} → {test_end-1} (size {test_end - test_start})")

    # -----------------------------
    # 3. Load z-bounds and midpoints
    # -----------------------------
    if not os.path.exists(Z_BOUNDS_FILE):
        raise FileNotFoundError(f"{Z_BOUNDS_FILE} not found. Run prep_tokens.py first.")
    z_bounds_df = pd.read_csv(Z_BOUNDS_FILE)
    z_mid = load_z_midpoints(df_proc, z_bounds_df)
    print("z_midpoints per token:", z_mid)

    # -----------------------------
    # 4. Load model
    # -----------------------------
    if not os.path.exists(CHECKPOINT):
        raise FileNotFoundError(f"{CHECKPOINT} not found. Train full model first.")

    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print("Using device:", device)

    model = TimeSeriesTransformer(
        num_tokens=11,
        token_emb_dim=32,
        feature_dim=5,
        model_dim=64,
        num_heads=4,
        num_layers=4,
        dropout=0.1,
        max_seq_len=128,
    ).to(device)

    state_dict = torch.load(CHECKPOINT, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()

    # -----------------------------
    # 5. Loop over test range and collect EV_z stats
    # -----------------------------
    ev_z_list = []
    ev_r_list = []      # expected return in raw space (approx)
    max_prob_list = []
    entropy_list = []

    num_rows_df = len(df_proc)

    with torch.no_grad():
        for seq_idx in range(test_start, test_end):
            tok_seq = tokens[seq_idx]        # [128]
            feat_seq = features[seq_idx]     # [128, 5]

            tok_tensor = torch.from_numpy(tok_seq).unsqueeze(0).to(device)
            feat_tensor = torch.from_numpy(feat_seq).unsqueeze(0).to(device)

            logits = model(tok_tensor, feat_tensor)       # [1, 11]
            probs = F.softmax(logits, dim=-1)[0].cpu().numpy()  # [11]

            # Expected z-move for this bar
            EV_z = float((probs * z_mid).sum())

            # Map seq idx to df idx
            label_df_idx = CONTEXT_WINDOW + seq_idx
            if label_df_idx >= num_rows_df:
                break

            # Approx expected return: EV_z * local volatility (our 'vol' feature)
            # if 'vol' exists
            if "vol" in df_proc.columns:
                local_vol = float(df_proc["vol"].iloc[label_df_idx])
                EV_r = EV_z * local_vol
            else:
                EV_r = np.nan

            max_p = float(probs.max())
            ent = entropy_from_probs(probs)

            ev_z_list.append(EV_z)
            ev_r_list.append(EV_r)
            max_prob_list.append(max_p)
            entropy_list.append(ent)

    ev_z_arr = np.array(ev_z_list, dtype=np.float64)
    ev_r_arr = np.array(ev_r_list, dtype=np.float64)
    max_prob_arr = np.array(max_prob_list, dtype=np.float64)
    entropy_arr = np.array(entropy_list, dtype=np.float64)

    print("\n=== EV_z Statistics (test set) ===")
    print(f"N samples: {len(ev_z_arr)}")
    print(f"Mean EV_z: {ev_z_arr.mean():.4f}")
    print(f"Std EV_z:  {ev_z_arr.std():.4f}")
    print(f"Min EV_z:  {ev_z_arr.min():.4f}")
    print(f"Max EV_z:  {ev_z_arr.max():.4f}")
    for q in [1, 5, 10, 25, 50, 75, 90, 95, 99]:
        print(f"{q:2d}th pct EV_z: {np.percentile(ev_z_arr, q):.4f}")

    print("\nFraction of |EV_z| above some thresholds:")
    for thr in [0.02, 0.05, 0.10, 0.20, 0.30, 0.50, 1.0]:
        frac = np.mean(np.abs(ev_z_arr) > thr)
        print(f"|EV_z| > {thr:.2f}: {frac * 100:.2f}% of bars")

    print("\n=== EV_r (approx expected return) Stats (if vol present) ===")
    if not np.all(np.isnan(ev_r_arr)):
        print(f"Mean EV_r: {np.nanmean(ev_r_arr) * 100:.5f}%")
        print(f"Std EV_r:  {np.nanstd(ev_r_arr) * 100:.5f}%")
        for q in [50, 75, 90, 95, 99]:
            print(f"{q:2d}th pct |EV_r|: {np.nanpercentile(np.abs(ev_r_arr), q) * 100:.5f}%")
    else:
        print("vol column not found; EV_r not computed.")

    print("\n=== Confidence (max_prob) Stats ===")
    print(f"Mean max_prob: {max_prob_arr.mean():.4f}")
    print(f"Std  max_prob: {max_prob_arr.std():.4f}")
    for q in [50, 75, 90, 95, 99]:
        print(f"{q:2d}th pct max_prob: {np.percentile(max_prob_arr, q):.4f}")

    print("\n=== Entropy Stats (nats) ===")
    print(f"Mean entropy: {entropy_arr.mean():.4f}")
    print(f"Std  entropy: {entropy_arr.std():.4f}")
    for q in [50, 75, 90, 95, 99]:
        print(f"{q:2d}th pct entropy: {np.percentile(entropy_arr, q):.4f}")

    print("\nDone.")
    

if __name__ == "__main__":
    main()
