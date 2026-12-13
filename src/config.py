import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
    ALLOWED_CHAT_ID = int(os.getenv("ALLOWED_CHAT_ID", "0"))
    EXCHANGE_API_KEY = os.getenv("EXCHANGE_API_KEY")
    EXCHANGE_SECRET = os.getenv("EXCHANGE_SECRET")
    IS_PAPER_TRADING = os.getenv("IS_PAPER_TRADING", "True") == "True"
    GRADUATION_THRESHOLD = float(os.getenv("GRADUATION_THRESHOLD", "0.9"))
    MIN_TRADES_FOR_GRADUATION = int(os.getenv("MIN_TRADES_FOR_GRADUATION", "10"))
    PORT = int(os.getenv("PORT", "7860"))
    
    DB_PATH = "data/trading_bot.db"
    SYMBOLS = ["BTC/USDT", "ETH/USDT", "SOL/USDT", "AVAX/USDT", "LINK/USDT", "DOT/USDT", "MATIC/USDT"]
    TIMEFRAMES = ["1m", "3m", "5m"]
    CORRELATION_THRESHOLD = 0.65
    CORRELATION_LOOKBACK = 60
    
    # Strategy settings
    TAKE_PROFIT_PCT = 0.05  # Minimum TP
    STOP_LOSS_PCT = 0.02    # Minimum SL
    LEVERAGE = 10
