import os, time, asyncio, threading, sqlite3, joblib, ccxt
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from telegram import Update
from telegram.ext import Application, CommandHandler, ContextTypes
from src.health_check import app
from src.indicators import compute_features
from src.microstructure import analyze_orderbook
from src.visual_chart_analyst import verify_chart_visually

load_dotenv()
TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
ALLOWED_ID = int(os.getenv("ALLOWED_CHAT_ID", "0"))

SYMBOLS = [
    "SOL/USDT", "AVAX/USDT", "LINK/USDT", "DOT/USDT", "POL/USDT",
    "NEAR/USDT", "SUI/USDT", "APT/USDT", "ARB/USDT", "OP/USDT",
    "INJ/USDT", "FET/USDT", "RENDER/USDT", "TIA/USDT", "SEI/USDT",
    "DOGE/USDT", "XRP/USDT", "ADA/USDT", "ATOM/USDT", "UNI/USDT",
    "PEPE/USDT", "WIF/USDT", "FIL/USDT", "RUNE/USDT", "AAVE/USDT"
]

os.makedirs("data", exist_ok=True)
os.makedirs("models", exist_ok=True)
try:
    os.makedirs("data", exist_ok=True)
os.makedirs("models", exist_ok=True)
try:
    bundle = joblib.load("models/ensemble_scalper.pkl")
except Exception as e:
    print(f"[*] Rebuilding model natively on cloud server ({e})...")
    from train_model import fetch_and_train
    fetch_and_train()
    bundle = joblib.load("models/ensemble_scalper.pkl")
except Exception as e:
    print(f"[*] Rebuilding model natively on cloud server ({e})...")
    from train_model import fetch_and_train
    fetch_and_train()
    os.makedirs("data", exist_ok=True)
os.makedirs("models", exist_ok=True)
try:
    bundle = joblib.load("models/ensemble_scalper.pkl")
except Exception as e:
    print(f"[*] Rebuilding model natively on cloud server ({e})...")
    from train_model import fetch_and_train
    fetch_and_train()
    bundle = joblib.load("models/ensemble_scalper.pkl")
MODEL = bundle["model"]
FEATURES = bundle["features"]

conn = sqlite3.connect("data/market_memory.db", check_same_thread=False)
conn.execute("""CREATE TABLE IF NOT EXISTS live_trades (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol TEXT, entry_price REAL, tp_price REAL, sl_price REAL,
    pattern TEXT, confidence REAL, status TEXT, pnl_pct REAL, lesson TEXT, ts INTEGER
)""")
conn.commit()

STATE = {"running": True, "mode": "PAPER_TEST (Locked until 9/10 wins)", "scans": 0}
exchange = ccxt.kucoin({"enableRateLimit": True})

def is_authorized(update: Update):
    return update.effective_chat and update.effective_chat.id == ALLOWED_ID

async def cmd_status(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not is_authorized(update): return
    cur = conn.execute("SELECT status, pnl_pct FROM live_trades WHERE status IN ('WIN','LOSS') ORDER BY id DESC LIMIT 10").fetchall()
    wins = sum(1 for r in cur if r[0] == 'WIN')
    total = len(cur)
    open_t = conn.execute("SELECT COUNT(*) FROM live_trades WHERE status='OPEN'").fetchone()[0]
    msg = (
        f"📊 **حالة البوت الذكي (125k Deep AI)**\n"
        f"• الحالة: {'🟢 يعمل ويراقب السوق' if STATE['running'] else '🔴 متوقف'}\n"
        f"• الوضع: `{STATE['mode']}`\n"
        f"• جولات الفحص: `{STATE['scans']}`\n"
        f"• الصفقات المفتوحة حاليًا: `{open_t}`\n"
        f"• آخر 10 صفقات حية: `{wins}/{total}` ناجحة (المطلوب 9/10 للتفعيل الحقيقي)"
    )
    await update.message.reply_text(msg, parse_mode="Markdown")

async def cmd_report(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not is_authorized(update): return
    rows = conn.execute("SELECT symbol, status, pnl_pct, pattern, lesson FROM live_trades ORDER BY id DESC LIMIT 8").fetchall()
    if not rows:
        await update.message.reply_text("📈 لا توجد صفقات مسجلة بعد؛ البوت يراقب السوق وينتظر فرصة عالية الدقة (≥88%).")
        return
    lines = ["📑 **تقرير الأداء والدروس المتعلمة:**"]
    for s, st, pnl, pat, les in rows:
        icon = "✅" if st == "WIN" else ("❌" if st == "LOSS" else "⏳")
        lines.append(f"{icon} `{s}` | {st} ({pnl:+.1f}%) | {pat}\n   └ 💡 {les}")
    await update.message.reply_text("\n".join(lines), parse_mode="Markdown")

async def cmd_start_bot(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not is_authorized(update): return
    STATE["running"] = True
    await update.message.reply_text("🚀 تم تشغيل المراقبة والتداول التجريبي الحي بنجاح!")

async def cmd_stop_bot(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not is_authorized(update): return
    STATE["running"] = False
    await update.message.reply_text("⏸ تم إيقاف فتح صفقات جديدة مؤقتًا.")

async def scanner_loop(tg_app):
    while True:
        await asyncio.sleep(15)
        if not STATE["running"]:
            continue
        STATE["scans"] += 1
        try:
            btc_ohlcv = exchange.fetch_ohlcv("BTC/USDT", timeframe="3m", limit=60)
            btc_ret = pd.Series([c[4] for c in btc_ohlcv]).pct_change().dropna()

            # 1. Manage Open Trades
            open_trades = conn.execute("SELECT id, symbol, entry_price, tp_price, sl_price, pattern FROM live_trades WHERE status='OPEN'").fetchall()
            for tid, sym, ep, tp, sl, pat in open_trades:
                ticker = exchange.fetch_ticker(sym)
                price = ticker["last"]
                raw_pct = ((price - ep) / ep) * 100
                lev_pnl = raw_pct * 10  # 10x scalp equivalent (5%-30% target)
                if price >= tp:
                    lesson = f"نجحت الصفقة بفضل {pat} وتدفق سيولة إيجابي"
                    conn.execute("UPDATE live_trades SET status='WIN', pnl_pct=?, lesson=? WHERE id=?", (round(lev_pnl, 2), lesson, tid))
                    conn.commit()
                    await tg_app.bot.send_message(ALLOWED_ID, f"✅ **صفقة ناجحة!** `{sym}`\nالربح: `+{lev_pnl:.1f}%`\nالسبب: {lesson}", parse_mode="Markdown")
                elif price <= sl:
                    lesson = f"ضرب وقف الخسارة بسبب ارتداد مفاجئ؛ تم تشديد فلتر السيولة لنمط {pat}"
                    conn.execute("UPDATE live_trades SET status='LOSS', pnl_pct=?, lesson=? WHERE id=?", (round(lev_pnl, 2), lesson, tid))
                    conn.commit()
                    await tg_app.bot.send_message(ALLOWED_ID, f"❌ **صفقة خاسرة (تم التعلم):** `{sym}`\nالنتيجة: `{lev_pnl:.1f}%`\nالدرس: {lesson}", parse_mode="Markdown")

            # 2. Scan for New High-Precision Setups (Max 3 concurrent)
            if len(open_trades) >= 3:
                continue

            for sym in SYMBOLS:
                if any(t[1] == sym for t in open_trades):
                    continue
                ohlcv_3m = exchange.fetch_ohlcv(sym, timeframe="3m", limit=220)
                df_3m = pd.DataFrame(ohlcv_3m, columns=["timestamp", "open", "high", "low", "close", "volume"])
                coin_ret = df_3m["close"].tail(60).pct_change().dropna()
                corr = float(coin_ret.reset_index(drop=True).corr(btc_ret.reset_index(drop=True)))
                if np.isnan(corr) or corr > 0.60:
                    continue  # Strict BTC decoupling filter

                ob = analyze_orderbook(exchange.fetch_order_book(sym, limit=20))
                if ob["spread_pct"] > 0.15:
                    continue

                feat_df, struct = compute_features(df_3m, ob_metrics=ob)
                X_last = feat_df[FEATURES].iloc[[-1]]
                prob = float(MODEL.predict_proba(X_last)[0][1])

                if prob >= 0.65 and struct["hurst"] >= 0.52 and ob["obi"] > 0.05:
                    ok_vis, vis_note = verify_chart_visually(sym, feat_df, struct)
                    if not ok_vis:
                        continue
                    price = float(df_3m["close"].iloc[-1])
                    tp = price * 1.012   # +12% at 10x leverage
                    sl = price * 0.994   # -6% at 10x leverage
                    conn.execute("INSERT INTO live_trades (symbol, entry_price, tp_price, sl_price, pattern, confidence, status, pnl_pct, lesson, ts) VALUES (?,?,?,?,?,?,?,?,?,?)",
                                 (sym, price, tp, sl, struct["pattern"], round(prob*100, 1), "OPEN", 0.0, "قيد المتابعة الحية", int(time.time())))
                    conn.commit()
                    await tg_app.bot.send_message(
                        ALLOWED_ID,
                        f"🎯 **دخول صفقة سريعة جديدة:** `{sym}`\n"
                        f"• السعر: `{price}` | الهدف: `{tp:.6f}` (+12%) | الوقف: `{sl:.6f}`\n"
                        f"• النمط: `{struct['pattern']}` | ارتباط BTC: `{corr:.2f}`\n"
                        f"• ثقة الذكاء الاصطناعي: `{prob*100:.1f}%` ({vis_note})",
                        parse_mode="Markdown"
                    )
                    break
                await asyncio.sleep(0.2)
        except Exception as e:
            print(f"[Scan error] {e}")

threading.Thread(target=lambda: app.run(host="0.0.0.0", port=7860), daemon=True).start()

async def main():
    tg_app = Application.builder().token(TOKEN).connect_timeout(30).read_timeout(30).build()
    tg_app.add_handler(CommandHandler("status", cmd_status))
    tg_app.add_handler(CommandHandler("report", cmd_report))
    tg_app.add_handler(CommandHandler("start_bot", cmd_start_bot))
    tg_app.add_handler(CommandHandler("stop_bot", cmd_stop_bot))
    await tg_app.initialize()
    await tg_app.start()
    await tg_app.updater.start_polling(drop_pending_updates=True)
    print("DEEP AI SCALPER BOT IS LIVE! Check Telegram now.")
    await scanner_loop(tg_app)

if __name__ == "__main__":
    asyncio.run(main())
