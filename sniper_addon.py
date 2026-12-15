import asyncio, ccxt, pandas as pd
from telegram import Update
from telegram.ext import ContextTypes

SNIPER = {"bal": 100.0, "w": 0, "l": 0, "tr": None, "scans": 0}
ex = ccxt.okx({"enableRateLimit": True})

def rsi14(s):
    d = s.diff()
    g = d.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    l = (-d.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    return 100 - (100 / (1 + g / (l + 1e-8)))

async def cmd_sniper(update: Update, context: ContextTypes.DEFAULT_TYPE):
    op = SNIPER["tr"]["sym"] if SNIPER["tr"] else "None"
    msg = "Sniper Pro (Parallel 30s) | Scans: {} | Bal: ${:.2f} | Record: {}W/{}L | Open: {}".format(
        SNIPER["scans"], SNIPER["bal"], SNIPER["w"], SNIPER["l"], op
    )
    await update.message.reply_text(msg)

async def check_single_coin(sym, sem):
    async with sem:
        try:
            ohlcv = await asyncio.to_thread(ex.fetch_ohlcv, sym, "3m", None, 60)
            df = pd.DataFrame(ohlcv, columns=["t", "o", "h", "l", "c", "v"])
            e9 = df["c"].ewm(span=9).mean()
            e21 = df["c"].ewm(span=21).mean()
            e50 = df["c"].ewm(span=50).mean()
            r = rsi14(df["c"]).iloc[-1]
            v_avg = df["v"].rolling(20).mean().iloc[-1]

            if (df["c"].iloc[-1] > e50.iloc[-1] and e21.iloc[-1] > e50.iloc[-1]
                and e9.iloc[-2] <= e21.iloc[-2] and e9.iloc[-1] > e21.iloc[-1]
                and 45 <= r <= 64 and df["v"].iloc[-1] > v_avg * 1.3):
                return (sym, float(df["c"].iloc[-1]), float(r))
        except Exception:
            pass
        return None

async def sniper_loop(bot, chat_id, symbols):
    sem = asyncio.Semaphore(5)  # يفحص 5 عملات في نفس اللحظة لتفادي حظر OKX
    while True:
        await asyncio.sleep(30)
        SNIPER["scans"] += 1
        try:
            tr = SNIPER["tr"]
            if tr:
                ticker = await asyncio.to_thread(ex.fetch_ticker, tr["sym"])
                p = ticker["last"]
                pnl = ((p - tr["ep"]) / tr["ep"]) * 500
                if pnl >= 2.5 and tr["sl"] < 0:
                    tr["sl"] = 0.2
                if pnl >= 6.0 or pnl <= tr["sl"]:
                    SNIPER["bal"] += SNIPER["bal"] * (pnl / 100)
                    if pnl > 0: SNIPER["w"] += 1
                    else: SNIPER["l"] += 1
                    sym_closed = tr["sym"]
                    SNIPER["tr"] = None
                    msg = "[Sniper Close] {} | PnL: {:+.2f}% | Bal: ${:.2f}".format(sym_closed, pnl, SNIPER["bal"])
                    await bot.send_message(chat_id, msg)
                continue

            btc = await asyncio.to_thread(ex.fetch_ohlcv, "BTC/USDT", "5m", None, 5)
            if ((btc[-1][4] - btc[-4][4]) / btc[-4][4]) * 100 < -0.25:
                continue

            # فحص جميع العملات الـ 20 في وقت واحد بالتوازي
            results = await asyncio.gather(*(check_single_coin(sym, sem) for sym in symbols))
            hits = [res for res in results if res is not None]

            if hits:
                # اختيار أفضل عملة من حيث قوة الزخم (RSI الأقرب للمثالي 55)
                best_sym, p, r = sorted(hits, key=lambda x: abs(x[2] - 55))[0]
                SNIPER["tr"] = {"sym": best_sym, "ep": p, "sl": -2.5}
                msg = "[Sniper Parallel Entry] {} @ ${:.4f} (RSI: {:.1f} | Matches: {})".format(best_sym, p, r, len(hits))
                await bot.send_message(chat_id, msg)
        except Exception:
            pass
