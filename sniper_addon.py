import asyncio, ccxt, pandas as pd
from telegram import Update
from telegram.ext import CommandHandler, ContextTypes

SNIPER = {"bal": 100.0, "w": 0, "l": 0, "tr": None}
ex = ccxt.okx({"enableRateLimit": True})

def rsi14(s):
    d = s.diff()
    g = d.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    l = (-d.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    return 100 - (100 / (1 + g / (l + 1e-8)))

async def cmd_sniper(update: Update, context: ContextTypes.DEFAULT_TYPE):
    op = SNIPER["tr"]["sym"] if SNIPER["tr"] else "None"
    await update.message.reply_text(f"Sniper 24/7 | Bal: ${SNIPER["bal"]:.2f} | Record: {SNIPER["w"]}W/{SNIPER["l"]}L | Open: {op}")

async def sniper_loop(bot, chat_id, symbols):
    while True:
        await asyncio.sleep(15)
        try:
            tr = SNIPER["tr"]
            if tr:
                p = ex.fetch_ticker(tr["sym"])["last"]
                pnl = ((p - tr["ep"]) / tr["ep"]) * 500
                if pnl >= 2.5 and tr["sl"] < 0: tr["sl"] = 0.2
                if pnl >= 6.0 or pnl <= tr["sl"]:
                    SNIPER["bal"] += SNIPER["bal"] * (pnl / 100)
                    if pnl > 0: SNIPER["w"] += 1
                    else: SNIPER["l"] += 1
                    SNIPER["tr"] = None
                    await bot.send_message(chat_id, f"[Sniper Close] {tr["sym"]} | PnL: {pnl:+.2f}% | Bal: ${SNIPER["bal"]:.2f}")
                continue
            btc = ex.fetch_ohlcv("BTC/USDT", "5m", limit=5)
            if ((btc[-1][4] - btc[-4][4]) / btc[-4][4]) * 100 < -0.25: continue
            for sym in symbols:
                df = pd.DataFrame(ex.fetch_ohlcv(sym, "3m", limit=60), columns=["t","o","h","l","c","v"])
                e9, e21, e50 = df["c"].ewm(span=9).mean(), df["c"].ewm(span=21).mean(), df["c"].ewm(span=50).mean()
                r = rsi14(df["c"]).iloc[-1]
                if df["c"].iloc[-1] > e50.iloc[-1] and e21.iloc[-1] > e50.iloc[-1] and e9.iloc[-2] <= e21.iloc[-2] and e9.iloc[-1] > e21.iloc[-1] and 45 <= r <= 64:
                    p = float(df["c"].iloc[-1])
                    SNIPER["tr"] = {"sym": sym, "ep": p, "sl": -2.5}
                    await bot.send_message(chat_id, f"[Sniper Entry] {sym} @ ${p:.4f} (RSI: {r:.1f})")
                    break
                await asyncio.sleep(0.2)
        except Exception:
            pass
