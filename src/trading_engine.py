import time
from datetime import datetime
from .exchange import ExchangeInterface
from .strategy import ScalpingStrategy
from .database import log_trade, update_trade, get_rolling_win_rate, init_db
from .config import Config

class TradingEngine:
    def __init__(self, telegram_bot=None):
        self.exchange = ExchangeInterface()
        self.strategy = ScalpingStrategy()
        self.telegram_bot = telegram_bot
        self.is_running = False
        self.active_trades = {}
        init_db()

    async def start(self):
        self.is_running = True
        if self.telegram_bot:
            await self.telegram_bot.send_message("Bot started and searching for independent movers...")
        
        while self.is_running:
            try:
                await self.run_iteration()
                time.sleep(10) # 10 seconds between iterations
            except Exception as e:
                print(f"Error in main loop: {e}")
                time.sleep(60)

    def stop(self):
        self.is_running = False

    async def run_iteration(self):
        # 1. Check active trades
        await self.monitor_trades()

        # 2. Check for new signals
        if len(self.active_trades) >= 3: # Max 3 concurrent trades
            return

        btc_df = self.exchange.fetch_ohlcv("BTC/USDT", timeframe='1m', limit=Config.CORRELATION_LOOKBACK)
        if btc_df is None: return

        for symbol in Config.SYMBOLS:
            if symbol == "BTC/USDT" or symbol in self.active_trades:
                continue
            
            target_df = self.exchange.fetch_ohlcv(symbol, timeframe='1m', limit=Config.CORRELATION_LOOKBACK)
            if target_df is None: continue

            signal, data = self.strategy.check_signal(target_df, btc_df)
            if signal:
                await self.execute_trade(symbol, signal, data)

    async def execute_trade(self, symbol, side, data):
        # Graduation Gate Check
        win_rate = get_rolling_win_rate()
        is_paper = Config.IS_PAPER_TRADING or (win_rate < Config.GRADUATION_THRESHOLD)
        
        mode_str = "PAPER" if is_paper else "LIVE"
        msg = f"🚀 [{mode_str}] {side.upper()} Signal for {symbol}\nEntry: {data['entry']:.4f}\nTP: {data['tp']:.4f}\nSL: {data['sl']:.4f}"
        if self.telegram_bot:
            await self.telegram_bot.send_message(msg)

        # Log to DB
        trade_id = log_trade({
            'symbol': symbol,
            'side': side,
            'entry_price': data['entry'],
            'tp': data['tp'],
            'sl': data['sl'],
            'status': 'open',
            'indicators_at_entry': data['indicators'],
            'is_paper': is_paper,
            'amount': 100 # Default $100 position size for example
        })
        
        self.active_trades[symbol] = {
            'id': trade_id,
            'side': side,
            'entry': data['entry'],
            'tp': data['tp'],
            'sl': data['sl'],
            'is_paper': is_paper
        }

    async def monitor_trades(self):
        to_remove = []
        for symbol, trade in self.active_trades.items():
            ticker = self.exchange.get_ticker(symbol)
            price = ticker['last']
            
            # Check TP/SL
            hit_tp = (trade['side'] == 'buy' and price >= trade['tp']) or (trade['side'] == 'sell' and price <= trade['tp'])
            hit_sl = (trade['side'] == 'buy' and price <= trade['sl']) or (trade['side'] == 'sell' and price >= trade['sl'])
            
            if hit_tp or hit_sl:
                result = 'win' if hit_tp else 'loss'
                pnl = (price - trade['entry']) if trade['side'] == 'buy' else (trade['entry'] - price)
                pnl_pct = pnl / trade['entry']
                
                update_trade(trade['id'], {
                    'status': 'closed',
                    'exit_price': price,
                    'exit_time': datetime.utcnow(),
                    'result': result,
                    'pnl': pnl * 10, # Assuming 10x leverage
                    'pnl_pct': pnl_pct * 10
                })
                
                msg = f"🏁 Trade Closed: {symbol}\nResult: {result.upper()}\nPrice: {price:.4f}\nPNL: {pnl_pct*100*10:.2f}%"
                if self.telegram_bot:
                    await self.telegram_bot.send_message(msg)
                
                to_remove.append(symbol)
                
        for symbol in to_remove:
            del self.active_trades[symbol]
