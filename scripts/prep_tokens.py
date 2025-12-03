import os
import numpy as np
import pandas as pd

# -----------------------------
# CONFIG
# -----------------------------
RAW_FILE = os.path.join("data", "raw", "BTCUSDT_5m_binance.csv")
OUT_FILE = os.path.join("data", "processed", "btcusdt_tokens.csv")

CONTEXT_WINDOW = 128        # for later sequence building
VOL_WINDOW = 100            # bars for rolling volatility (~8h on 5m)
MIN_ROWS = VOL_WINDOW + 5   # warmup

# Desired percentiles for z-score buckets (for 11 tokens)
PCTS = [1, 5, 15, 30, 45, 55, 70, 85, 95, 99]

TOKEN_NAMES = [
    "DOWN_HUGE",
    "DOWN_VBIG",
    "DOWN_BIG",
    "DOWN_MED",
    "DOWN_SMALL",
    "FLAT",
    "UP_SMALL",
    "UP_MED",
    "UP_BIG",
    "UP_VBIG",
    "UP_HUGE",
]


def main():
    # -----------------------------
    # 1. Load raw data
    # -----------------------------
    if not os.path.exists(RAW_FILE):
        raise FileNotFoundError(f"{RAW_FILE} not found. Run downloader first.")

    df = pd.read_csv(RAW_FILE)

    # Adapt to downloader column names
    # For the downloader I gave you earlier, columns are:
    # open_time, open, high, low, close, volume, close_time, ...
    rename_map = {
        "open_time": "timestamp",
        "Open time": "timestamp",  # just in case of different CSV headers
    }
    for k, v in rename_map.items():
        if k in df.columns:
            df.rename(columns={k: v}, inplace=True)

    # Keep only what we need
    keep_cols = ["timestamp", "open", "high", "low", "close", "volume"]
    missing = [c for c in keep_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in raw file: {missing}")

    df = df[keep_cols].copy()

    # Ensure sorted by time
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.sort_values("timestamp").reset_index(drop=True)

    # Cast numeric columns
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)

    # -----------------------------
    # 2. Compute returns (close-to-close)
    # -----------------------------
    df["return"] = df["close"].pct_change()  # (C_t - C_{t-1}) / C_{t-1}

    # Drop the first row (no return)
    df = df.iloc[1:].reset_index(drop=True)

    # -----------------------------
    # 3. Rolling volatility (σ)
    # -----------------------------
    df["vol"] = df["return"].rolling(VOL_WINDOW).std()

    # Drop warmup rows where vol is NaN
    df = df.iloc[MIN_ROWS:].reset_index(drop=True)

    # -----------------------------
    # 4. z-scores (normalized returns)
    # -----------------------------
    df["z"] = df["return"] / df["vol"]

    # Remove infinities / NaNs from z
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["z"])

    # -----------------------------
    # 5. Derive token boundaries from z-percentiles
    # -----------------------------
    z_values = df["z"].values
    bounds = np.percentile(z_values, PCTS)

    print("Z-score percentile bounds:")
    for pct, b in zip(PCTS, bounds):
        print(f"  {pct}% -> {b:.4f}")

    # Save bounds for inspection
    os.makedirs(os.path.dirname(OUT_FILE), exist_ok=True)
    df_bounds = pd.DataFrame({"percentile": PCTS, "z_bound": bounds})
    bounds_file = OUT_FILE.replace(".csv", "_z_bounds.csv")
    df_bounds.to_csv(bounds_file, index=False)
    print(f"Saved z-bounds to {bounds_file}")

    # -----------------------------
    # 6. Token assignment
    # -----------------------------
    def assign_token(z):
        # (-inf, b0] → token 0
        if z <= bounds[0]:
            return 0
        # (b0, b1], (b1, b2], ..., (b8, b9] → tokens 1..9
        for i in range(1, len(bounds)):
            if bounds[i - 1] < z <= bounds[i]:
                return i
        # (b9, +inf) → token 10
        return len(bounds)

    df["token_id"] = df["z"].apply(assign_token)
    df["token_name"] = df["token_id"].apply(lambda i: TOKEN_NAMES[i])

    # -----------------------------
    # 7. Extra features
    #    - body_range_ratio
    #    - range_pct
    #    - volume_zscore
    # -----------------------------

    # Candle body and range for candle quality metric
    df["body"] = (df["close"] - df["open"]).abs()
    df["range"] = (df["high"] - df["low"])

    # body_range_ratio = |close - open| / (high - low)
    df["body_range_ratio"] = (df["body"] / df["range"]).replace([np.inf, -np.inf], np.nan)
    df["body_range_ratio"] = df["body_range_ratio"].fillna(0.0).clip(0, 1)

    # Drop helper columns
    df.drop(columns=["body", "range"], inplace=True)

    # Range as % of previous close
    df["range_pct"] = (df["high"] - df["low"]) / df["close"].shift(1)
    df["range_pct"] = df["range_pct"].replace([np.inf, -np.inf], np.nan).fillna(0.0)

    # Volume z-score (rolling 100 bars)
    vol_window = 100
    vol_mean = df["volume"].rolling(vol_window).mean()
    vol_std = df["volume"].rolling(vol_window).std()
    df["volume_zscore"] = (df["volume"] - vol_mean) / vol_std
    df["volume_zscore"] = df["volume_zscore"].replace([np.inf, -np.inf], np.nan).fillna(0.0)

    # -----------------------------
    # 8. Save processed dataset
    # -----------------------------
    df.to_csv(OUT_FILE, index=False)
    print(f"Saved processed & tokenized data to {OUT_FILE}")
    print("Columns:", df.columns.tolist())
    print("\nToken distribution (relative):")
    print(df["token_name"].value_counts(normalize=True))


if __name__ == "__main__":
    main()
