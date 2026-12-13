import ccxt
import pandas as pd
import numpy as np
from .config import Config

class ExchangeInterface:
    def __init__(self):
        self.exchange = ccxt.binance({
            'apiKey': Config.EXCHANGE_API_KEY,
            'secret': Config.EXCHANGE_SECRET,
            'enableRateLimit': True,
            'options': {
                'defaultType': 'future',
            }
        })
        if Config.IS_PAPER_TRADING:
            self.exchange.set_sandbox_mode(True)

    def fetch_ohlcv(self, symbol, timeframe='1m', limit=100):
        try:
            ohlcv = self.exchange.fetch_ohlcv(symbol, timeframe, limit=limit)
            df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
            return df
        except Exception as e:
            print(f"Error fetching OHLCV for {symbol}: {e}")
            return None

    def get_ticker(self, symbol):
        return self.exchange.fetch_ticker(symbol)

    def get_balance(self):
        return self.exchange.fetch_balance()

    def create_order(self, symbol, type, side, amount, price=None, params={}):
        return self.exchange.create_order(symbol, type, side, amount, price, params)

    def cancel_order(self, id, symbol):
        return self.exchange.cancel_order(id, symbol)
