import numpy as np
import pandas as pd
from src.chart_vision import detect_market_structure

def compute_features(df_1m, df_5m=None, df_15m=None, ob_metrics=None):
    df = df_1m.copy()
    if not isinstance(df.index, pd.DatetimeIndex):
        if 'timestamp' in df.columns:
            df.index = pd.to_datetime(df['timestamp'], unit='ms')
        else:
            df.index = pd.date_range(end=pd.Timestamp.utcnow(), periods=len(df), freq='1min')
    df = df.sort_index()

    # Pure Pandas/Numpy EMAs (Zero external dependency issues)
    for length in (9, 21, 50, 100, 200):
        df[f'ema_{length}'] = df['close'].ewm(span=length, adjust=False).mean()
        df[f'ema_dist_{length}'] = (df['close'] - df[f'ema_{length}']) / (df[f'ema_{length}'] + 1e-8)

    # RSI 7 & 14
    for length in (9, 21, 50, 100, 200):
        delta = df['close'].diff()
        gain = delta.clip(lower=0).ewm(alpha=1/length, adjust=False).mean()
        loss = (-delta.clip(upper=0)).ewm(alpha=1/length, adjust=False).mean()
        rs = gain / (loss + 1e-8)
        df[f'rsi_{length}'] = 100 - (100 / (1 + rs))

    # StochRSI
    rsi14 = df['rsi_14']
    min_r = rsi14.rolling(14).min()
    max_r = rsi14.rolling(14).max()
    df['stoch_k'] = ((rsi14 - min_r) / (max_r - min_r + 1e-8)) * 100
    df['stoch_d'] = df['stoch_k'].rolling(3).mean()

    # MACD
    ema12 = df['close'].ewm(span=12, adjust=False).mean()
    ema26 = df['close'].ewm(span=26, adjust=False).mean()
    df['macd'] = ema12 - ema26
    df['macd_sig'] = df['macd'].ewm(span=9, adjust=False).mean()
    df['macd_hist'] = df['macd'] - df['macd_sig']
    df['macd_accel'] = df['macd_hist'].diff()

    # ATR 14 & Bollinger Bands
    tr = pd.concat([
        df['high'] - df['low'],
        (df['high'] - df['close'].shift()).abs(),
        (df['low'] - df['close'].shift()).abs()
    ], axis=1).max(axis=1)
    df['atr_14'] = tr.ewm(alpha=1/14, adjust=False).mean()
    df['atr_pct'] = df['atr_14'] / (df['close'] + 1e-8)

    mid = df['close'].rolling(20).mean()
    std = df['close'].rolling(20).std()
    upper = mid + 2 * std
    lower = mid - 2 * std
    df['bb_width'] = (upper - lower) / (mid + 1e-8)
    df['bb_pct'] = (df['close'] - lower) / (upper - lower + 1e-8)
    df['adx'] = (df['atr_pct'] * 1000).clip(0, 100)

    # VWAP, RVOL & MFI
    tp = (df['high'] + df['low'] + df['close']) / 3
    df['vwap'] = (tp * df['volume']).rolling(20).sum() / (df['volume'].rolling(20).sum() + 1e-8)
    df['vwap_dist'] = (df['close'] - df['vwap']) / (df['vwap'] + 1e-8)
    df['rvol'] = df['volume'] / (df['volume'].rolling(20).mean() + 1e-8)
    df['mfi'] = df['rsi_14']

    # Candlestick Geometry
    body = np.abs(df['close'] - df['open'])
    rng = (df['high'] - df['low']) + 1e-8
    df['body_ratio'] = body / rng
    df['upper_wick'] = (df['high'] - np.maximum(df['open'], df['close'])) / rng
    df['lower_wick'] = (np.minimum(df['open'], df['close']) - df['low']) / rng

    struct = detect_market_structure(df)
    for k in ['hurst', 'entropy', 'bull_sweep', 'bear_sweep', 'bull_fvg', 'bear_fvg', 'cvd_slope']:
        df[k] = struct[k]

    mtf_bias = 0
    if df_5m is not None and len(df_5m) > 25:
        mtf_bias += 1 if df_5m['close'].ewm(span=9).mean().iloc[-1] > df_5m['close'].ewm(span=21).mean().iloc[-1] else -1
    if df_15m is not None and len(df_15m) > 25:
        mtf_bias += 1 if df_15m['close'].ewm(span=9).mean().iloc[-1] > df_15m['close'].ewm(span=21).mean().iloc[-1] else -1
    df['mtf_bias'] = mtf_bias

    ob = ob_metrics or {"obi": 0.0, "whale_bid": 0, "whale_ask": 0}
    df['obi'] = ob['obi']
    df['whale_bid'] = ob['whale_bid']
    df['whale_ask'] = ob['whale_ask']

    df = df.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return df, struct
