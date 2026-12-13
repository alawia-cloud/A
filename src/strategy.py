from .indicators import Indicators
from .config import Config
from .ml_model import MLModel

class ScalpingStrategy:
    def __init__(self):
        self.ml_model = MLModel()

    def check_signal(self, df_target, df_btc):
        # 1. BTC Correlation Filter
        corr, beta = Indicators.calculate_correlation(df_target, df_btc)
        if corr > Config.CORRELATION_THRESHOLD:
            return None, f"High BTC correlation: {corr:.2f}"

        # 2. Add indicators
        df = Indicators.add_indicators(df_target)
        last_row = df.iloc[-1]
        
        # 3. ML Prediction
        ml_score = self.ml_model.predict(df)
        
        # 4. Technical Rules
        # Long Signal: EMA9 > EMA21, RSI < 70, Price > VWAP, High Relative Volume, ML Score > 0.6
        if (last_row['ema_9'] > last_row['ema_21'] and 
            last_row['rsi'] < 70 and 
            last_row['close'] > last_row['vwap'] and 
            last_row['rel_vol'] > 1.2 and 
            ml_score > 0.6):
            
            return 'buy', {
                'entry': last_row['close'],
                'tp': last_row['close'] * (1 + Config.TAKE_PROFIT_PCT),
                'sl': last_row['close'] * (1 - Config.STOP_LOSS_PCT),
                'indicators': last_row.to_dict(),
                'ml_score': ml_score
            }

        # Short Signal: EMA9 < EMA21, RSI > 30, Price < VWAP, High Relative Volume, ML Score < 0.4
        if (last_row['ema_9'] < last_row['ema_21'] and 
            last_row['rsi'] > 30 and 
            last_row['close'] < last_row['vwap'] and 
            last_row['rel_vol'] > 1.2 and 
            ml_score < 0.4):
            
            return 'sell', {
                'entry': last_row['close'],
                'tp': last_row['close'] * (1 - Config.TAKE_PROFIT_PCT),
                'sl': last_row['close'] * (1 + Config.STOP_LOSS_PCT),
                'indicators': last_row.to_dict(),
                'ml_score': ml_score
            }

        return None, "No technical alignment"
