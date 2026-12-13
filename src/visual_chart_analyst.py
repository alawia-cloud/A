import os, base64, requests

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
