from pathlib import Path
import time
import pandas as pd
import requests
import yfinance as yf

RAW_DIR = Path("data/raw")
CONSTITUENTS_DIR = RAW_DIR / "constituents"
RAW_DIR.mkdir(parents=True, exist_ok=True)
CONSTITUENTS_DIR.mkdir(parents=True, exist_ok=True)

START_DATE = "2015-01-01"
END_DATE = "2026-12-20"
NIFTY50_CSV_URL = "https://www.niftyindices.com/IndexConstituent/ind_nifty50list.csv"


def clean_yf_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Flatten MultiIndex columns returned by recent yfinance versions."""
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.index = pd.to_datetime(df.index).tz_localize(None)
    return df


def download_single(ticker: str, save_path: Path, retries: int = 3) -> bool:
    for attempt in range(1, retries + 1):
        try:
            df = yf.download(
                ticker,
                start=START_DATE,
                end=END_DATE,
                auto_adjust=False,
                progress=False,
            )
            if df is not None and not df.empty:
                df = clean_yf_columns(df)
                df.to_csv(save_path)
                print(f"[OK] {ticker:<15} -> {len(df)} rows saved")
                return True
        except Exception as e:
            print(f"[WARN] {ticker} attempt {attempt} failed: {e}")
        time.sleep(1.5)
    print(f"[FAIL] {ticker} could not be downloaded.")
    return False


def fetch_constituent_list() -> list[str]:
    save_path = RAW_DIR / "nifty50_constituents.csv"
    headers = {"User-Agent": "Mozilla/5.0"}
    resp = requests.get(NIFTY50_CSV_URL, headers=headers, timeout=15)
    resp.raise_for_status()
    save_path.write_bytes(resp.content)

    df = pd.read_csv(save_path)
    symbols = [f"{sym.strip()}.NS" for sym in df["Symbol"].dropna().unique()]
    print(f"[OK] Fetched {len(symbols)} Nifty 50 constituent symbols.")
    return symbols


def main():
    print("--- 1. Downloading Core Indices ---")
    download_single("^NSEI", RAW_DIR / "nifty50_index.csv")
    download_single("^INDIAVIX", RAW_DIR / "india_vix.csv")

    print("\n--- 2. Downloading Nifty 50 Constituent List & Stocks ---")
    try:
        symbols = fetch_constituent_list()
    except Exception as e:
        print(f"[ERROR] Could not auto-fetch constituent CSV: {e}")
        print(f"Manually download it from {NIFTY50_CSV_URL} and save as {RAW_DIR / 'nifty50_constituents.csv'}")
        return

    for sym in symbols:
        out_file = CONSTITUENTS_DIR / f"{sym.replace('.NS', '')}.csv"
        if not out_file.exists():
            download_single(sym, out_file)
            time.sleep(0.3)  # gentle pacing to avoid Yahoo rate limits


if __name__ == "__main__":
    main()