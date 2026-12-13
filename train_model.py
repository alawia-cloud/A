import os, time, sqlite3, joblib, ccxt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier, ExtraTreesClassifier, VotingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import TimeSeriesSplit
from src.indicators import compute_features

os.makedirs("models", exist_ok=True)
os.makedirs("data", exist_ok=True)

SYMBOLS = [
    "SOL/USDT", "AVAX/USDT", "LINK/USDT", "DOT/USDT", "POL/USDT",
    "NEAR/USDT", "SUI/USDT", "APT/USDT", "ARB/USDT", "OP/USDT",
    "INJ/USDT", "FET/USDT", "RENDER/USDT", "TIA/USDT", "SEI/USDT",
    "DOGE/USDT", "XRP/USDT", "ADA/USDT", "ATOM/USDT", "UNI/USDT",
    "PEPE/USDT", "WIF/USDT", "FIL/USDT", "RUNE/USDT", "AAVE/USDT"
]

def fetch_paginated(exchange, symbol, timeframe="3m", batches=5):
    all_rows = []
    since = exchange.milliseconds() - (batches * 1000 * 3 * 60 * 1000)
    for _ in range(batches):
        try:
            ohlcv = exchange.fetch_ohlcv(symbol, timeframe=timeframe, since=since, limit=1000)
            if not ohlcv:
                break
            all_rows.extend(ohlcv)
            since = ohlcv[-1][0] + 1
            time.sleep(0.15)
        except Exception:
            break
    seen = set()
    unique_rows = []
    for r in all_rows:
        if r[0] not in seen:
            seen.add(r[0])
            unique_rows.append(r)
    return unique_rows

def fetch_and_train():
    exchange = ccxt.binance({"enableRateLimit": True})
    conn = sqlite3.connect("data/market_memory.db")
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("CREATE TABLE IF NOT EXISTS historical_candles (symbol TEXT, ts INTEGER, open REAL, high REAL, low REAL, close REAL, volume REAL, PRIMARY KEY (symbol, ts))")

    all_X, all_y = [], []
    total_raw_candles = 0
    print("[*] Fetching 100,000+ historical candles across 25 active pairs...")
    for sym in SYMBOLS:
        ohlcv = fetch_paginated(exchange, sym, timeframe="3m", batches=5)
        if not ohlcv or len(ohlcv) < 500:
            print(f"  [!] Skip {sym}")
            continue
        total_raw_candles += len(ohlcv)
        conn.executemany("INSERT OR IGNORE INTO historical_candles VALUES (?,?,?,?,?,?,?)",
                         [(sym, c[0], c[1], c[2], c[3], c[4], c[5]) for c in ohlcv])
        conn.commit()

        df = pd.DataFrame(ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"])
        feat_df, _ = compute_features(df)

        future_max = feat_df['high'].shift(-6).rolling(6).max()
        future_min = feat_df['low'].shift(-6).rolling(6).min()
        target = ((future_max - feat_df['close']) / feat_df['close'] >= 0.012) & ((feat_df['close'] - future_min) / feat_df['close'] < 0.006)
        feat_df['target'] = target.astype(int)
        feat_df = feat_df.iloc[200:-6]

        drop_cols = ['timestamp', 'open', 'high', 'low', 'close', 'volume', 'target']
        feature_cols = [c for c in feat_df.columns if c not in drop_cols]
        all_X.append(feat_df[feature_cols])
        all_y.append(feat_df['target'])
        print(f"  [+] {sym}: {len(ohlcv)} candles | Golden setups: {feat_df['target'].sum()}")

    X = pd.concat(all_X, ignore_index=True)
    y = pd.concat(all_y, ignore_index=True)
    print(f"\n[*] Total stored candles: {total_raw_candles} | Training samples: {len(X)} | Total Golden Setups: {y.sum()}")
    print("[*] Training Deep Calibrated Stacking Ensemble (HGB + RF + ExtraTrees)...")

    base_ensemble = VotingClassifier(estimators=[
        ("hgb", HistGradientBoostingClassifier(max_iter=250, learning_rate=0.04, max_depth=7, random_state=42)),
        ("rf", RandomForestClassifier(n_estimators=180, max_depth=10, n_jobs=-1, random_state=42)),
        ("et", ExtraTreesClassifier(n_estimators=180, max_depth=10, n_jobs=-1, random_state=42))
    ], voting="soft")

    calibrated_model = CalibratedClassifierCV(base_ensemble, method="isotonic", cv=TimeSeriesSplit(n_splits=4))
    calibrated_model.fit(X, y)

    joblib.dump({"model": calibrated_model, "features": list(X.columns)}, "models/ensemble_scalper.pkl")
    print("[+] SUCCESS! 100k+ Deep Model saved to models/ensemble_scalper.pkl")

if __name__ == "__main__":
    fetch_and_train()
