import requests
import time
import pandas as pd
from datetime import datetime, timezone

# ==========================
# CONFIG
# ==========================

SYMBOL = "BTCUSDT"
INTERVAL = "5m"
LIMIT = 1000  # max allowed per request
START_DATE = "2019-01-01 00:00:00"  # <-- change if you want shorter/longer history
OUTPUT_FILE = f"{SYMBOL}_{INTERVAL}_binance.csv"

# ==========================
# HELPER: convert datetime -> ms timestamp
# ==========================

def to_milliseconds(dt_str: str) -> int:
    """Convert 'YYYY-MM-DD HH:MM:SS' (UTC) to milliseconds since epoch."""
    dt = datetime.strptime(dt_str, "%Y-%m-%d %H:%M:%S")
    dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)

# ==========================
# MAIN DOWNLOAD LOOP
# ==========================

def download_klines(symbol, interval, start_time_ms, limit=1000):
    url = "https://api.binance.com/api/v3/klines"
    all_klines = []

    current_start = start_time_ms

    while True:
        params = {
            "symbol": symbol,
            "interval": interval,
            "limit": limit,
            "startTime": current_start
        }

        resp = requests.get(url, params=params)
        if resp.status_code != 200:
            print("Error:", resp.status_code, resp.text)
            break

        klines = resp.json()

        if not klines:
            print("No more data returned. Stopping.")
            break

        all_klines.extend(klines)

        # Progress info
        open_time_last = klines[-1][0]
        dt_last = datetime.fromtimestamp(open_time_last / 1000, tz=timezone.utc)
        print(f"Fetched {len(klines)} klines. Last open time: {dt_last}")

        # Next start time = last open time + one interval (5 minutes)
        current_start = open_time_last + 5 * 60 * 1000

        # Be nice to the API
        time.sleep(0.2)

    return all_klines

def main():
    start_ms = to_milliseconds(START_DATE)
    print(f"Downloading {INTERVAL} data for {SYMBOL} starting from {START_DATE} (ms={start_ms})")

    klines = download_klines(SYMBOL, INTERVAL, start_ms, LIMIT)

    if not klines:
        print("No data downloaded.")
        return

    # Convert to DataFrame
    cols = [
        "open_time",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "close_time",
        "quote_asset_volume",
        "number_of_trades",
        "taker_buy_base_volume",
        "taker_buy_quote_volume",
        "ignore",
    ]

    df = pd.DataFrame(klines, columns=cols)

    # Convert time columns to readable datetime
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df["close_time"] = pd.to_datetime(df["close_time"], unit="ms", utc=True)

    # Sort just in case
    df = df.sort_values("open_time").reset_index(drop=True)

    # Save to CSV
    df.to_csv(OUTPUT_FILE, index=False)
    print(f"Saved {len(df)} rows to {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
