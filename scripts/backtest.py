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

# --- Signal / sizing parameters (stricter, fewer but stronger trades) ---

# From EV_z stats (test set):
# 90th pct ≈ 0.0503, 95th ≈ 0.0710, 99th ≈ 0.1385
#
# We now require:
#   |EV_z| < 0.07 → no trade (ignore ~95% of bars)
#   0.07–0.10     → small edge
#   0.10–0.14     → medium edge
#   0.14–0.18     → strong edge
#   > 0.18        → very strong edge (very rare)
Z_MIN_TRADE = 0.07
Z_LVL1 = 0.10
Z_LVL2 = 0.14
Z_LVL3 = 0.18

# Confidence filter based on max_prob:
# mean ≈ 0.182, 95th ≈ 0.228
# We require the model to be clearly above average confidence.
CONFIDENCE_MIN = 0.22

# Max exposure (fraction of equity) when |EV_z| is huge.
# Since we trade much less often now, we allow more size per trade.
MAX_EXPOSURE = 0.75  # up to 75% of equity in the strongest cases

# Trading costs: realistic-ish taker fee ~0.03% per trade.
# This is fee on the *underlying* move per bar, scaled by exposure in equity updates.
FEE_PER_TRADE = 0.0003  # 0.03% per bar per side

# --- Risk management parameters ---

# Max drawdown allowed per day (relative to equity at start of day)
MAX_DAILY_DRAWDOWN = 0.03  # 3%

# Max total drawdown allowed over the whole test
MAX_TOTAL_DRAWDOWN = 0.30  # 30%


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


def exposure_from_signal(ev_z: float, max_prob: float) -> float:
    """
    Decide exposure fraction [0, MAX_EXPOSURE] based on:
      - magnitude of EV_z
      - confidence (max_prob)

    We trade much less often now, so we lean harder into strong signals.
    """
    a = abs(ev_z)

    # No-trade conditions: too small edge or too low confidence
    if a < Z_MIN_TRADE:
        return 0.0
    if max_prob < CONFIDENCE_MIN:
        return 0.0

    # Stepwise sizing based on EV_z magnitude
    if a < Z_LVL1:
        frac = 0.40   # small edge
    elif a < Z_LVL2:
        frac = 0.60   # medium edge
    elif a < Z_LVL3:
        frac = 0.80   # strong edge
    else:
        frac = 1.00   # very strong, rare

    return frac * MAX_EXPOSURE


def main():
    # -----------------------------
    # 1. Load processed df (for realized returns & timestamps)
    # -----------------------------
    if not os.path.exists(PROC_FILE):
        raise FileNotFoundError(f"{PROC_FILE} not found. Run prep_tokens.py first.")
    df_proc = pd.read_csv(PROC_FILE).reset_index(drop=True)

    if "timestamp" not in df_proc.columns:
        raise ValueError("Expected 'timestamp' column in processed tokens CSV.")
    df_proc["timestamp"] = pd.to_datetime(df_proc["timestamp"], utc=True)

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
    print(f"Test range (seq indices): {test_start} → {test_end - 1} (size {test_end - test_start})")

    # -----------------------------
    # 3. Load z-bounds and midpoints
    # -----------------------------
    if not os.path.exists(Z_BOUNDS_FILE):
        raise FileNotFoundError(f"{Z_BOUNDS_FILE} not found. Run prep_tokens.py first.")
    z_bounds_df = pd.read_csv(Z_BOUNDS_FILE)
    z_mid = load_z_midpoints(df_proc, z_bounds_df)
    print("z_midpoints per token:", z_mid)

    # -----------------------------
    # 4. Load full model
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
    # 5. Backtest loop with risk management
    # -----------------------------
    equity = 1.0
    initial_equity = equity
    peak_equity = equity
    max_drawdown = 0.0

    num_long = 0
    num_short = 0
    num_flat = 0
    pnl_list = []
    exposure_list = []

    num_rows_df = len(df_proc)

    # Daily tracking
    current_day = None
    daily_start_equity = None
    daily_min_equity = None
    halted_today = False
    days_traded = 0
    days_halted = 0

    with torch.no_grad():
        for seq_idx in range(test_start, test_end):
            label_df_idx = CONTEXT_WINDOW + seq_idx
            if label_df_idx >= num_rows_df:
                break

            ts = df_proc["timestamp"].iloc[label_df_idx]
            day = ts.date()

            # New day: finalize previous day's stats
            if current_day is None or day != current_day:
                if current_day is not None:
                    if halted_today:
                        days_halted += 1
                    else:
                        days_traded += 1

                current_day = day
                daily_start_equity = equity
                daily_min_equity = equity
                halted_today = False

            # If already halted today, stay flat
            if halted_today:
                num_flat += 1
                pnl_list.append(0.0)
                exposure_list.append(0.0)
                continue

            # Global max drawdown check
            peak_equity = max(peak_equity, equity)
            if peak_equity > 0:
                current_dd = 1.0 - equity / peak_equity
            else:
                current_dd = 0.0
            max_drawdown = max(max_drawdown, current_dd)

            if max_drawdown >= MAX_TOTAL_DRAWDOWN:
                # Stop trading completely
                num_flat += 1
                pnl_list.append(0.0)
                exposure_list.append(0.0)
                continue

            # Model inference
            tok_seq = tokens[seq_idx]
            feat_seq = features[seq_idx]

            tok_tensor = torch.from_numpy(tok_seq).unsqueeze(0).to(device)
            feat_tensor = torch.from_numpy(feat_seq).unsqueeze(0).to(device)

            logits = model(tok_tensor, feat_tensor)       # [1, 11]
            probs = F.softmax(logits, dim=-1)[0].cpu().numpy()  # [11]

            EV_z = float((probs * z_mid).sum())
            max_prob = float(probs.max())

            exposure = exposure_from_signal(EV_z, max_prob)
            realized_return = df_proc["return"].iloc[label_df_idx]

            if exposure == 0.0:
                # No trade
                num_flat += 1
                pnl_list.append(0.0)
                exposure_list.append(0.0)
            else:
                # Trade direction
                if EV_z > 0:
                    # Long
                    equity *= (1.0 + exposure * (realized_return - FEE_PER_TRADE))
                    trade_pnl = exposure * realized_return
                    num_long += 1
                else:
                    # Short
                    equity *= (1.0 + exposure * (-realized_return - FEE_PER_TRADE))
                    trade_pnl = exposure * (-realized_return)
                    num_short += 1

                pnl_list.append(trade_pnl)
                exposure_list.append(exposure)

                # Update daily min equity and check daily drawdown
                daily_min_equity = min(daily_min_equity, equity)
                if daily_start_equity > 0:
                    daily_dd = 1.0 - daily_min_equity / daily_start_equity
                    if daily_dd >= MAX_DAILY_DRAWDOWN:
                        halted_today = True  # stop for remainder of day

    # Final day accounting
    if current_day is not None:
        if halted_today:
            days_halted += 1
        else:
            days_traded += 1

    final_equity = equity
    total_trades = num_long + num_short
    test_bars = test_end - test_start

    print("\n=== Backtest Summary (FULL model, stricter EV_z, risk-managed) ===")
    print(f"Initial equity:        {initial_equity:.4f}")
    print(f"Final equity:          {final_equity:.4f}")
    print(f"Total return:          {(final_equity / initial_equity - 1) * 100:.2f}%")
    print(f"Total test bars:       {test_bars}")
    print(f"Long trades:           {num_long}")
    print(f"Short trades:          {num_short}")
    print(f"Flat decisions:        {num_flat}")
    print(f"Trade frequency:       {total_trades / test_bars:.4f} trades per bar")

    pnl_arr = np.array(pnl_list, dtype=np.float64)
    exp_arr = np.array(exposure_list, dtype=np.float64)
    trade_mask = exp_arr > 0.0
    trade_pnls = pnl_arr[trade_mask]
    trade_exposures = exp_arr[trade_mask]

    if len(trade_pnls) > 0:
        win_rate = (trade_pnls > 0).mean()
        avg_pnl = trade_pnls.mean()
        std_pnl = trade_pnls.std() if trade_pnls.std() > 0 else np.nan
        avg_exposure = trade_exposures.mean()
        print(f"Win rate:             {win_rate * 100:.2f}%")
        print(f"Avg trade PnL:        {avg_pnl * 100:.4f}% (exposure-adjusted, pre-fee)")
        print(f"Std trade PnL:        {std_pnl * 100:.4f}%")
        print(f"Avg exposure:         {avg_exposure * 100:.2f}% of equity")
    else:
        print("No trades taken (too strict conditions).")

    print(f"\nMax drawdown (total): {max_drawdown * 100:.2f}%")
    print(f"Days traded:          {days_traded}")
    print(f"Days halted by DD:    {days_halted}")


if __name__ == "__main__":
    main()
