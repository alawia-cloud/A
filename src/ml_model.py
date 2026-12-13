from sklearn.ensemble import HistGradientBoostingClassifier as LGBMClassifier
import pandas as pd
import numpy as np
import os
import pickle
from .config import Config

class MLModel:
    def __init__(self, model_name="scalper_model"):
        self.model_path = f"data/{model_name}.pkl"
        self.model = None
        if os.path.exists(self.model_path):
            with open(self.model_path, 'rb') as f:
                self.model = pickle.load(f)

    def prepare_features(self, df):
        # Use indicators as features
        features = df[['rsi', 'rel_vol', 'ema_9', 'ema_21', 'vwap']].copy()
        features['ema_diff'] = features['ema_9'] - features['ema_21']
        features['price_to_vwap'] = df['close'] / df['vwap']
        return features.dropna()

    def train(self, df):
        features = self.prepare_features(df)
        if len(features) < 100:
            return False
        
        # Target: 1 if next 5 periods close is higher, 0 otherwise
        target = (df['close'].shift(-5) > df['close']).astype(int)
        target = target.loc[features.index]
        
        train_data = lgb.Dataset(features, label=target)
        params = {
            'objective': 'binary',
            'metric': 'binary_logloss',
            'boosting_type': 'gbdt',
            'num_leaves': 31,
            'learning_rate': 0.05,
            'feature_fraction': 0.9
        }
        
        self.model = lgb.train(params, train_data, num_boost_round=100)
        with open(self.model_path, 'wb') as f:
            pickle.dump(self.model, f)
        return True

    def predict(self, df):
        if self.model is None:
            return 0.5
        features = self.prepare_features(df.tail(1))
        if features.empty:
            return 0.5
        return self.model.predict(features)[0]
