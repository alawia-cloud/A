from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, Boolean, JSON
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from datetime import datetime
import json
from .config import Config

Base = declarative_base()

class Trade(Base):
    __tablename__ = 'trades'
    id = Column(Integer, primary_key=True)
    symbol = Column(String)
    side = Column(String)  # 'buy' or 'sell'
    entry_price = Column(Float)
    exit_price = Column(Float)
    amount = Column(Float)
    tp = Column(Float)
    sl = Column(Float)
    status = Column(String)  # 'open', 'closed', 'cancelled'
    result = Column(String)  # 'win', 'loss'
    pnl = Column(Float)
    pnl_pct = Column(Float)
    entry_time = Column(DateTime, default=datetime.utcnow)
    exit_time = Column(DateTime)
    indicators_at_entry = Column(JSON)
    market_regime = Column(String)
    is_paper = Column(Boolean)

class LearningData(Base):
    __tablename__ = 'learning_data'
    id = Column(Integer, primary_key=True)
    timestamp = Column(DateTime, default=datetime.utcnow)
    feature_weights = Column(JSON)
    rolling_win_rate = Column(Float)
    learned_lessons = Column(String)

engine = create_engine(f'sqlite:///{Config.DB_PATH}')
Session = sessionmaker(bind=engine)

def init_db():
    Base.metadata.create_all(engine)

def log_trade(trade_data):
    session = Session()
    new_trade = Trade(**trade_data)
    session.add(new_trade)
    session.commit()
    trade_id = new_trade.id
    session.close()
    return trade_id

def update_trade(trade_id, update_data):
    session = Session()
    trade = session.query(Trade).filter(Trade.id == trade_id).first()
    if trade:
        for key, value in update_data.items():
            setattr(trade, key, value)
        session.commit()
    session.close()

def get_rolling_win_rate(limit=10):
    session = Session()
    trades = session.query(Trade).filter(Trade.status == 'closed').order_by(Trade.exit_time.desc()).limit(limit).all()
    if not trades:
        return 0.0
    wins = len([t for t in trades if t.result == 'win'])
    session.close()
    return wins / len(trades)
