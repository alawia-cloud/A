import numpy as np
import pandas as pd

def hurst_exponent(ts):
    ts = np.asarray(ts, dtype=float)
    if len(ts) < 30:
        return 0.5
    lags = range(2, min(20, len(ts) // 2))
    tau = [np.std(np.subtract(ts[lag:], ts[:-lag])) for lag in lags]
    tau = [t if t > 0 else 1e-8 for t in tau]
    poly = np.polyfit(np.log(list(lags)), np.log(tau), 1)
    return float(poly[0])

def shannon_entropy(returns):
    returns = np.asarray(returns, dtype=float)
    if len(returns) < 20:
        return 1.0
    hist, _ = np.histogram(returns, bins=10, density=True)
    hist = hist[hist > 0]
    return float(-np.sum(hist * np.log2(hist + 1e-12)))

def detect_market_structure(df):
    highs = df['high'].values
    lows = df['low'].values
    closes = df['close'].values
    volumes = df['volume'].values
    opens = df['open'].values

    # Liquidity Sweep (Stop Hunt) & FVG Detection
    recent_high = np.max(highs[-15:-2]) if len(highs) > 15 else np.max(highs)
    recent_low = np.min(lows[-15:-2]) if len(lows) > 15 else np.min(lows)
    bull_sweep = 1 if (lows[-1] < recent_low and closes[-1] > recent_low) else 0
    bear_sweep = 1 if (highs[-1] > recent_high and closes[-1] < recent_high) else 0

    bull_fvg = 1 if (len(lows) > 3 and lows[-1] > highs[-3]) else 0
    bear_fvg = 1 if (len(highs) > 3 and highs[-1] < lows[-3]) else 0

    # Cumulative Volume Delta (CVD) Approximation
    candle_range = np.where((highs - lows) == 0, 1e-8, highs - lows)
    buy_vol = volumes * ((closes - lows) / candle_range)
    sell_vol = volumes * ((highs - closes) / candle_range)
    cvd = np.cumsum(buy_vol - sell_vol)
    cvd_slope = (cvd[-1] - cvd[-10]) / (np.mean(volumes[-10:]) + 1e-8) if len(cvd) > 10 else 0.0

    # Hurst & Entropy
    h_val = hurst_exponent(closes[-60:])
    ret = np.diff(np.log(closes[-60:] + 1e-8))
    ent = shannon_entropy(ret)

    # Liquidation Clusters (10x/25x/50x magnets)
    liq_above = recent_high * 1.015
    liq_below = recent_low * 0.985

    pattern = "None"
    if bull_sweep and bull_fvg:
        pattern = "Liquidity Sweep + Bullish FVG"
    elif bear_sweep and bear_fvg:
        pattern = "Liquidity Sweep + Bearish FVG"
    elif bull_sweep:
        pattern = "Bullish Stop Hunt"
    elif bear_sweep:
        pattern = "Bearish Stop Hunt"
    elif h_val > 0.60 and cvd_slope > 1.5:
        pattern = "High-Hurst Institutional Breakout"

    return {
        "hurst": round(h_val, 3),
        "entropy": round(ent, 3),
        "bull_sweep": bull_sweep,
        "bear_sweep": bear_sweep,
        "bull_fvg": bull_fvg,
        "bear_fvg": bear_fvg,
        "cvd_slope": round(float(cvd_slope), 3),
        "liq_above": round(float(liq_above), 6),
        "liq_below": round(float(liq_below), 6),
        "pattern": pattern
    }
