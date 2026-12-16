import asyncio, sqlite3, time, ccxt
import numpy as np
import pandas as pd
from telegram import Update
from telegram.ext import ContextTypes

ex = ccxt.okx({"enableRateLimit": True})
HYBRID_MEM = {"scans": 0, "tr": None, "market_size": 0}
STABLE_BASES = {"USDC", "FDUSD", "TUSD", "USDP", "DAI", "EUR", "GBP", "PYUSD", "USDT"}

def _db():
    c = sqlite3.connect("data/market_memory.db", check_same_thread=False)
    c.execute("""CREATE TABLE IF NOT EXISTS hybrid_state (
        id INTEGER PRIMARY KEY CHECK (id = 1),
        bal REAL, wins INTEGER, losses INTEGER
    )""")
    c.execute("""CREATE TABLE IF NOT EXISTS hybrid_trades (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        sym TEXT, side TEXT, ep REAL, exit_p REAL,
        pnl REAL, reason TEXT, ts INTEGER
    )""")
    row = c.execute("SELECT bal, wins, losses FROM hybrid_state WHERE id=1").fetchone()
    if not row:
        c.execute("INSERT INTO hybrid_state (id, bal, wins, losses) VALUES (1, 100.0, 0, 0)")
    c.commit()
    return c

def calc_rsi(s, period=14):
    d = s.diff()
    g = d.clip(lower=0).ewm(alpha=1/period, adjust=False).mean()
    l = (-d.clip(upper=0)).ewm(alpha=1/period, adjust=False).mean()
    return 100 - (100 / (1 + g / (l + 1e-8)))

def calc_hurst(ts):
    if len(ts) < 30:
        return 0.5
    lags = range(2, 15)
    tau = [np.std(np.subtract(ts[lag:], ts[:-lag])) for lag in lags]
    poly = np.polyfit(np.log(list(lags)), np.log([t + 1e-8 for t in tau]), 1)
    return float(poly[0])

async def get_all_active_market_coins(fallback_symbols):
    try:
        tickers = await asyncio.to_thread(ex.fetch_tickers)
        candidates = []
        for sym, t in tickers.items():
            if not sym.endswith("/USDT") or ":" in sym:
                continue
            base = sym.split("/")[0]
            if base in STABLE_BASES or base == "BTC":
                continue
            qv = float(t.get("quoteVolume") or 0)
            pct = abs(float(t.get("percentage") or 0))
            if qv >= 3000000:  # سيولة يومية لا تقل عن 3 مليون دولار
                candidates.append((sym, qv * (1 + pct / 10.0)))
        HYBRID_MEM["market_size"] = len(candidates)
        if candidates:
            candidates.sort(key=lambda x: x[1], reverse=True)
            return [c[0] for c in candidates[:40]]  # أنشط 40 عملة في كل السوق الآن
    except Exception:
        pass
    return fallback_symbols

async def cmd_hybrid(update: Update, context: ContextTypes.DEFAULT_TYPE):
    c = _db()
    bal, w, l = c.execute("SELECT bal, wins, losses FROM hybrid_state WHERE id=1").fetchone()
    recent = c.execute("SELECT pnl FROM hybrid_trades ORDER BY id DESC LIMIT 10").fetchall()
    w10 = sum(1 for r in recent if r[0] > 0)
    t10 = len(recent)
    tr = HYBRID_MEM["tr"]
    op_txt = "{} {} @ ${:.4f} (Peak: {:+.2f}%)".format(tr["side"], tr["sym"], tr["ep"], tr["peak"]) if tr else "None"
    msg = (
        "⚡ Hybrid Super-Engine (Full Market Radar 30s)\n"
        "• Mode: PAPER_TEST (Locked until 9/10 wins)\n"
        "• Market Scanned: {} liquid USDT coins (Top 40 active)\n"
        "• Parallel Scans: {}\n"
        "• Balance: ${:.2f} | Record: {}W / {}L\n"
        "• Last 10 Gate: {}/{} wins\n"
        "• Open Trade: {}"
    ).format(HYBRID_MEM["market_size"], HYBRID_MEM["scans"], bal, w, l, w10, t10, op_txt)
    await update.message.reply_text(msg)

async def evaluate_coin_hybrid(sym, btc_chg, sem):
    async with sem:
        try:
            ohlcv = await asyncio.to_thread(ex.fetch_ohlcv, sym, "3m", None, 70)
            df = pd.DataFrame(ohlcv, columns=["t", "o", "h", "l", "c", "v"])
            c_now = float(df["c"].iloc[-1])
            e9 = df["c"].ewm(span=9).mean()
            e21 = df["c"].ewm(span=21).mean()
            e50 = df["c"].ewm(span=50).mean()
            rsi = float(calc_rsi(df["c"]).iloc[-1])
            v_ratio = float(df["v"].iloc[-1] / (df["v"].rolling(20).mean().iloc[-1] + 1e-8))
            hurst = calc_hurst(df["c"].values)

            if hurst < 0.49 or v_ratio < 1.25:
                return None

            ob = await asyncio.to_thread(ex.fetch_order_book, sym, 15)
            bids = sum(b[1] for b in ob["bids"][:10])
            asks = sum(a[1] for a in ob["asks"][:10])
            obi = (bids - asks) / (bids + asks + 1e-8)
            spread = ((ob["asks"][0][0] - ob["bids"][0][0]) / ob["bids"][0][0]) * 100
            if spread > 0.15:
                return None

            if (btc_chg > -0.25 and c_now > e50.iloc[-1] and e21.iloc[-1] > e50.iloc[-1]
                and e9.iloc[-2] <= e21.iloc[-2] and e9.iloc[-1] > e21.iloc[-1]
                and 46 <= rsi <= 63 and obi > 0.03):
                score = (obi * 100) + v_ratio + (hurst * 10)
                return ("LONG", sym, c_now, rsi, obi, hurst, score)

            if (btc_chg < 0.25 and c_now < e50.iloc[-1] and e21.iloc[-1] < e50.iloc[-1]
                and e9.iloc[-2] >= e21.iloc[-2] and e9.iloc[-1] < e21.iloc[-1]
                and 37 <= rsi <= 54 and obi < -0.03):
                score = (abs(obi) * 100) + v_ratio + (hurst * 10)
                return ("SHORT", sym, c_now, rsi, obi, hurst, score)
        except Exception:
            pass
        return None

async def hybrid_loop(bot, chat_id, fallback_symbols):
    sem = asyncio.Semaphore(6)
    while True:
        await asyncio.sleep(30)
        HYBRID_MEM["scans"] += 1
        try:
            tr = HYBRID_MEM["tr"]
            if tr:
                ticker = await asyncio.to_thread(ex.fetch_ticker, tr["sym"])
                p = float(ticker["last"])
                raw_pct = ((p - tr["ep"]) / tr["ep"]) if tr["side"] == "LONG" else ((tr["ep"] - p) / tr["ep"])
                pnl = raw_pct * 500.0
                if pnl > tr["peak"]:
                    tr["peak"] = pnl
                if pnl >= 2.5 and tr["sl"] < 0.3:
                    tr["sl"] = 0.3
                if tr["peak"] >= 5.0:
                    trail_sl = tr["peak"] - 1.8
                    if trail_sl > tr["sl"]:
                        tr["sl"] = trail_sl

                if pnl <= tr["sl"]:
                    c = _db()
                    bal, w, l = c.execute("SELECT bal, wins, losses FROM hybrid_state WHERE id=1").fetchone()
                    bal += bal * (pnl / 100.0)
                    if pnl > 0:
                        w += 1
                        tag = "✅ [HYBRID WIN]"
                    else:
                        l += 1
                        tag = "❌ [HYBRID LOSS]"
                    c.execute("UPDATE hybrid_state SET bal=?, wins=?, losses=? WHERE id=1", (bal, w, l))
                    c.execute("INSERT INTO hybrid_trades (sym, side, ep, exit_p, pnl, reason, ts) VALUES (?,?,?,?,?,?,?)",
                              (tr["sym"], tr["side"], tr["ep"], p, round(pnl, 2), "Trailing/SL", int(time.time())))
                    c.commit()
                    sym_c, side_c, peak_c = tr["sym"], tr["side"], tr["peak"]
                    HYBRID_MEM["tr"] = None
                    msg = "{} {} ({}) Closed @ ${:.4f}\n• PnL: {:+.2f}% (Peak: {:+.2f}%)\n• Balance: ${:.2f} | Record: {}W/{}L".format(
                        tag, sym_c, side_c, p, pnl, peak_c, bal, w, l
                    )
                    await bot.send_message(chat_id, msg)
                continue

            btc = await asyncio.to_thread(ex.fetch_ohlcv, "BTC/USDT", "5m", None, 5)
            btc_chg = ((btc[-1][4] - btc[-4][4]) / btc[-4][4]) * 100.0

            dynamic_coins = await get_all_active_market_coins(fallback_symbols)
            results = await asyncio.gather(*(evaluate_coin_hybrid(s, btc_chg, sem) for s in dynamic_coins))
            hits = [r for r in results if r is not None]
            if hits:
                best = sorted(hits, key=lambda x: x[6], reverse=True)[0]
                side, sym, p, rsi, obi, hurst, _ = best
                HYBRID_MEM["tr"] = {"side": side, "sym": sym, "ep": p, "sl": -2.5, "peak": 0.0}
                msg = "⚡ [HYBRID {}] {} @ ${:.4f}\n• RSI: {:.1f} | Whale OBI: {:+.2f} | Hurst: {:.2f}".format(
                    side, sym, p, rsi, obi, hurst
                )
                await bot.send_message(chat_id, msg)
        except Exception:
            pass
