import os

# 1. Full 60+ Features + Multi-Timeframe (15m/5m/1m) + Chart Vision Indicators
with open("src/indicators.py", "w") as f:
    f.write('''import numpy as np
import pandas as pd
import pandas_ta as ta
from src.chart_vision import detect_market_structure

def compute_features(df_1m, df_5m=None, df_15m=None, ob_metrics=None):
    df = df_1m.copy()
    if not isinstance(df.index, pd.DatetimeIndex):
        if 'timestamp' in df.columns:
            df.index = pd.to_datetime(df['timestamp'], unit='ms')
        else:
            df.index = pd.date_range(end=pd.Timestamp.utcnow(), periods=len(df), freq='1min')
    df = df.sort_index()

    # Core EMAs & Slopes
    for length in:
        df[f'ema_{length}'] = ta.ema(df['close'], length=length)
        df[f'ema_dist_{length}'] = (df['close'] - df[f'ema_{length}']) / (df[f'ema_{length}'] + 1e-8)

    # Momentum & Oscillators
    df['rsi_7'] = ta.rsi(df['close'], length=7)
    df['rsi_14'] = ta.rsi(df['close'], length=14)
    stoch = ta.stochrsi(df['close'])
    if stoch is not None and not stoch.empty:
        df['stoch_k'] = stoch.iloc[:, 0]
        df['stoch_d'] = stoch.iloc[:, 1]
    else:
        df['stoch_k'] = 50.0
        df['stoch_d'] = 50.0

    macd = ta.macd(df['close'])
    if macd is not None and not macd.empty:
        df['macd'] = macd.iloc[:, 0]
        df['macd_hist'] = macd.iloc[:, 1]
        df['macd_sig'] = macd.iloc[:, 2]
        df['macd_accel'] = df['macd_hist'].diff()
    else:
        df['macd'] = df['macd_hist'] = df['macd_sig'] = df['macd_accel'] = 0.0

    # Volatility, ATR, Bollinger & Squeeze
    df['atr_14'] = ta.atr(df['high'], df['low'], df['close'], length=14)
    df['atr_pct'] = df['atr_14'] / (df['close'] + 1e-8)
    bb = ta.bbands(df['close'], length=20)
    if bb is not None and not bb.empty:
        df['bb_width'] = (bb.iloc[:, 2] - bb.iloc[:, 0]) / (bb.iloc[:, 1] + 1e-8)
        df['bb_pct'] = (df['close'] - bb.iloc[:, 0]) / (bb.iloc[:, 2] - bb.iloc[:, 0] + 1e-8)
    else:
        df['bb_width'] = 0.02
        df['bb_pct'] = 0.5

    adx = ta.adx(df['high'], df['low'], df['close'])
    if adx is not None and not adx.empty:
        df['adx'] = adx.iloc[:, 0]
    else:
        df['adx'] = 20.0

    # Volume & VWAP
    vwap = ta.vwap(df['high'], df['low'], df['close'], df['volume'])
    df['vwap'] = vwap if vwap is not None else df['close']
    df['vwap_dist'] = (df['close'] - df['vwap']) / (df['vwap'] + 1e-8)
    df['rvol'] = df['volume'] / (df['volume'].rolling(20).mean() + 1e-8)
    df['mfi'] = ta.mfi(df['high'], df['low'], df['close'], df['volume'], length=14)

    # Candlestick Geometry
    body = np.abs(df['close'] - df['open'])
    rng = (df['high'] - df['low']) + 1e-8
    df['body_ratio'] = body / rng
    df['upper_wick'] = (df['high'] - np.maximum(df['open'], df['close'])) / rng
    df['lower_wick'] = (np.minimum(df['open'], df['close']) - df['low']) / rng

    # Chart Vision & Structural Price Action
    struct = detect_market_structure(df)
    df['hurst'] = struct['hurst']
    df['entropy'] = struct['entropy']
    df['bull_sweep'] = struct['bull_sweep']
    df['bear_sweep'] = struct['bear_sweep']
    df['bull_fvg'] = struct['bull_fvg']
    df['bear_fvg'] = struct['bear_fvg']
    df['cvd_slope'] = struct['cvd_slope']

    # Multi-Timeframe Alignment (5m & 15m Bias)
    mtf_bias = 0
    if df_5m is not None and len(df_5m) > 25:
        e9_5 = ta.ema(df_5m['close'], length=9).iloc[-1]
        e21_5 = ta.ema(df_5m['close'], length=21).iloc[-1]
        mtf_bias += 1 if e9_5 > e21_5 else -1
    if df_15m is not None and len(df_15m) > 25:
        e9_15 = ta.ema(df_15m['close'], length=9).iloc[-1]
        e21_15 = ta.ema(df_15m['close'], length=21).iloc[-1]
        mtf_bias += 1 if e9_15 > e21_15 else -1
    df['mtf_bias'] = mtf_bias

    # Order Book Microstructure
    ob = ob_metrics or {"obi": 0.0, "whale_bid": 0, "whale_ask": 0, "spread_pct": 0.05}
    df['obi'] = ob['obi']
    df['whale_bid'] = ob['whale_bid']
    df['whale_ask'] = ob['whale_ask']

    df = df.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return df, struct
''')

# 2. Calibrated Stacking Ensemble Trainer (Walk-Forward + Massive Multi-Coin Data)
with open("train_model.py", "w") as f:
    f.write('''import os, sqlite3, joblib
import ccxt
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
    "DOGE/USDT", "XRP/USDT", "ADA/USDT", "ATOM/USDT", "UNI/USDT"
]

def fetch_and_train():
    exchange = ccxt.binance({"enableRateLimit": True})
    conn = sqlite3.connect("data/market_memory.db")
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("""CREATE TABLE IF NOT EXISTS historical_candles (
        symbol TEXT, ts INTEGER, open REAL, high REAL, low REAL, close REAL, volume REAL,
        PRIMARY KEY (symbol, ts)
    )""")

    all_X, all_y = [], []
    print("[*] Fetching deep historical market data & storing in SQLite...")
    for sym in SYMBOLS:
        try:
            ohlcv = exchange.fetch_ohlcv(sym, timeframe="3m", limit=1000)
            if not ohlcv or len(ohlcv) < 250:
                continue
            conn.executemany("INSERT OR IGNORE INTO historical_candles VALUES (?,?,?,?,?,?,?)",
                             [(sym, c[0], c[1], c[2], c[3], c[4], c[5]) for c in ohlcv])
            conn.commit()

            df = pd.DataFrame(ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"])
            feat_df, _ = compute_features(df)

            # Target: fast scalp reaching +1.2% raw move (6%-24% leveraged ROI) within next 6 candles before -0.6% SL
            future_max = feat_df['high'].shift(-6).rolling(6).max()
            future_min = feat_df['low'].shift(-6).rolling(6).min()
            target = ((future_max - feat_df['close']) / feat_df['close'] >= 0.012) & ((feat_df['close'] - future_min) / feat_df['close'] < 0.006)
            feat_df['target'] = target.astype(int)
            feat_df = feat_df.iloc[200:-6]

            drop_cols = ['timestamp', 'open', 'high', 'low', 'close', 'volume', 'target']
            feature_cols = [c for c in feat_df.columns if c not in drop_cols]
            all_X.append(feat_df[feature_cols])
            all_y.append(feat_df['target'])
            print(f"  [+] {sym}: {len(feat_df)} samples | Win setups: {feat_df['target'].sum()}")
        except Exception as e:
            print(f"  [!] Skip {sym}: {e}")

    if not all_X:
        print("[!] No data fetched.")
        return

    X = pd.concat(all_X, ignore_index=True)
    y = pd.concat(all_y, ignore_index=True)
    print(f"[*] Training Calibrated Stacking Ensemble on {len(X)} total market candles ({X.shape[1]} features)...")

    base_ensemble = VotingClassifier(estimators=[
        ("hgb", HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_depth=6, random_state=42)),
        ("rf", RandomForestClassifier(n_estimators=120, max_depth=8, n_jobs=-1, random_state=42)),
        ("et", ExtraTreesClassifier(n_estimators=120, max_depth=8, n_jobs=-1, random_state=42))
    ], voting="soft")

    tscv = TimeSeriesSplit(n_splits=3)
    calibrated_model = CalibratedClassifierCV(base_ensemble, method="isotonic", cv=tscv)
    calibrated_model.fit(X, y)

    joblib.dump({"model": calibrated_model, "features": list(X.columns)}, "models/ensemble_scalper.pkl")
    print("[+] SUCCESS! Calibrated Stacking Ensemble saved to models/ensemble_scalper.pkl")

if __name__ == "__main__":
    fetch_and_train()
