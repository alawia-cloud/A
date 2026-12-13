import numpy as np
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

    for length in [9, 21, 50, 100, 200]:
        df[f'ema_{length}'] = ta.ema(df['close'], length=length)
        df[f'ema_dist_{length}'] = (df['close'] - df[f'ema_{length}']) / (df[f'ema_{length}'] + 1e-8)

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
    df['adx'] = adx.iloc[:, 0] if (adx is not None and not adx.empty) else 20.0

    vwap = ta.vwap(df['high'], df['low'], df['close'], df['volume'])
    df['vwap'] = vwap if vwap is not None else df['close']
    df['vwap_dist'] = (df['close'] - df['vwap']) / (df['vwap'] + 1e-8)
    df['rvol'] = df['volume'] / (df['volume'].rolling(20).mean() + 1e-8)
    df['mfi'] = ta.mfi(df['high'], df['low'], df['close'], df['volume'], length=14)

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
        mtf_bias += 1 if ta.ema(df_5m['close'], length=9).iloc[-1] > ta.ema(df_5m['close'], length=21).iloc[-1] else -1
    if df_15m is not None and len(df_15m) > 25:
        mtf_bias += 1 if ta.ema(df_15m['close'], length=9).iloc[-1] > ta.ema(df_15m['close'], length=21).iloc[-1] else -1
    df['mtf_bias'] = mtf_bias

    ob = ob_metrics or {"obi": 0.0, "whale_bid": 0, "whale_ask": 0}
    df['obi'] = ob['obi']
    df['whale_bid'] = ob['whale_bid']
    df['whale_ask'] = ob['whale_ask']

    df = df.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return df, struct
