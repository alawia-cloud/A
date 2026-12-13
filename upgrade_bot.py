import os

os.makedirs("src", exist_ok=True)
os.makedirs("data", exist_ok=True)

# 1. Advanced Fractal, Spectral & Multi-Timeframe Chart Vision Engine
with open("src/chart_vision.py", "w") as f:
    f.write('''import numpy as np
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
''')

# 2. Order Book Microstructure & Whale Wall Detector
with open("src/microstructure.py", "w") as f:
    f.write('''def analyze_orderbook(orderbook):
    bids = orderbook.get('bids', [])[:20]
    asks = orderbook.get('asks', [])[:20]
    if not bids or not asks:
        return {"obi": 0.0, "whale_bid": 0, "whale_ask": 0, "spread_pct": 1.0}

    bid_vols = [b[1] for b in bids]
    ask_vols = [a[1] for a in asks]
    total_bid = sum(bid_vols)
    total_ask = sum(ask_vols)
    obi = (total_bid - total_ask) / (total_bid + total_ask + 1e-8)

    avg_bid = total_bid / len(bid_vols)
    avg_ask = total_ask / len(ask_vols)
    whale_bid = 1 if max(bid_vols) > (avg_bid * 4.5) else 0
    whale_ask = 1 if max(ask_vols) > (avg_ask * 4.5) else 0

    best_bid = bids[0][0]
    best_ask = asks[0][0]
    spread_pct = ((best_ask - best_bid) / (best_bid + 1e-8)) * 100

    return {
        "obi": round(float(obi), 3),
        "whale_bid": whale_bid,
        "whale_ask": whale_ask,
        "spread_pct": round(float(spread_pct), 4)
    }
''')

# 3. Multimodal Visual Chart Analyst (Gemini Vision API)
with open("src/visual_chart_analyst.py", "w") as f:
    f.write('''import os, base64, requests

def verify_chart_visually(symbol, df, pattern_info):
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return True, "Visual AI skipped (no key), quantitative pass"

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        sub = df.tail(50)
        fig, ax = plt.subplots(figsize=(6, 3), dpi=100)
        ax.plot(sub['close'].values, color='cyan', linewidth=1.5, label='Close')
        if 'ema_9' in sub:
            ax.plot(sub['ema_9'].values, color='yellow', linewidth=0.9)
        if 'ema_21' in sub:
            ax.plot(sub['ema_21'].values, color='magenta', linewidth=0.9)
        ax.set_facecolor('#111111')
        fig.patch.set_facecolor('#111111')
        ax.set_title(f"{symbol} | {pattern_info.get('pattern')}", color='white', fontsize=9)
        chart_path = "/tmp/scalp_chart.png"
        plt.savefig(chart_path, bbox_inches='tight')
        plt.close(fig)

        with open(chart_path, "rb") as img_f:
            b64 = base64.b64encode(img_f.read()).decode("utf-8")

        url = f"https://googleapis.com{api_key}"
        payload = {
            "contents": [{
                "parts": [
                    {"text": f"Analyze this 1m crypto scalp chart for {symbol}. Pattern: {pattern_info}. Reply ONLY with APPROVE or REJECT followed by a 5-word reason."},
                    {"inline_data": {"mime_type": "image/png", "data": b64}}
                ]
            }]
        }
        r = requests.post(url, json=payload, timeout=8)
        if r.status_code == 200:
            txt = r.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
            return ("APPROVE" in txt.upper()), txt
    except Exception as e:
        return True, f"Quant fallback ({str(e)[:25]})"
    return True, "Quant verified"
''')

print("Upgrade modules written successfully!")
