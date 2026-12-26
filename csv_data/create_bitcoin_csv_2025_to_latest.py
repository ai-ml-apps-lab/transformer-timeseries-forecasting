"""Download daily BTC/USD OHLCV data from 2025-01-01 through the latest
completed UTC day and save it as bitcoin_daily_2025_to_latest.csv.

Data source: public Bitstamp BTC/USD daily history maintained on GitHub.
Requires: pandas
Run: python create_bitcoin_csv_2025_to_latest.py
"""

from pathlib import Path
import sys

import pandas as pd

DATA_URL = (
    "https://raw.githubusercontent.com/rcaljouw/btc-price-history/"
    "main/data/btc-usd-daily.csv"
)
START_DATE = pd.Timestamp("2025-01-01")
OUTPUT_FILE = Path("bitcoin_daily_2025_to_latest.csv")


def main() -> int:
    try:
        data = pd.read_csv(DATA_URL)
    except Exception as exc:
        print(f"Could not download the source CSV: {exc}", file=sys.stderr)
        print("Check your internet connection and try again.", file=sys.stderr)
        return 1

    required = {"date", "open", "high", "low", "close", "volume"}
    missing = required.difference(data.columns)
    if missing:
        print(f"Source CSV is missing columns: {sorted(missing)}", file=sys.stderr)
        return 1

    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data = data.dropna(subset=["date"])
    data = data.loc[data["date"] >= START_DATE].copy()
    data = data.sort_values("date").drop_duplicates("date", keep="last")

    if data.empty:
        print("No observations were returned for the requested period.", file=sys.stderr)
        return 1

    # Keep only useful modeling columns, with the original daily OHLCV values.
    columns = ["date", "open", "high", "low", "close", "volume"]
    if "source" in data.columns:
        columns.append("source")
    data = data[columns]
    data["date"] = data["date"].dt.strftime("%Y-%m-%d")
    data.to_csv(OUTPUT_FILE, index=False)

    print(f"Saved: {OUTPUT_FILE.resolve()}")
    print(f"Rows: {len(data):,}")
    print(f"Date range: {data['date'].iloc[0]} to {data['date'].iloc[-1]}")
    print("Columns: " + ", ".join(data.columns))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
