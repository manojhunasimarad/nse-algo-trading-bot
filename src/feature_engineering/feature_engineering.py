import pandas as pd
import numpy as np
from loguru import logger

class FeatureEngineer:
    """
    Feature engineering for stock data:
    - Moving Averages
    - RSI, MACD
    - Bollinger Bands
    - Daily Returns and Volatility
    """

    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()

    def add_moving_averages(self, windows=[10, 50]):
        for w in windows:
            self.df[f"MA{w}"] = self.df['Close'].rolling(window=w).mean()
        logger.info(f"Added Moving Averages: {windows}")
        return self

    def add_rsi(self, period=14):
        delta = self.df['Close'].diff()
        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)
        avg_gain = gain.rolling(window=period).mean()
        avg_loss = loss.rolling(window=period).mean()
        rs = avg_gain / avg_loss
        self.df['RSI'] = 100 - (100 / (1 + rs))
        logger.info(f"Added RSI with period {period}")
        return self

    def add_macd(self, fast=12, slow=26, signal=9):
        ema_fast = self.df['Close'].ewm(span=fast, adjust=False).mean()
        ema_slow = self.df['Close'].ewm(span=slow, adjust=False).mean()
        self.df['MACD'] = ema_fast - ema_slow
        self.df['MACD_signal'] = self.df['MACD'].ewm(span=signal, adjust=False).mean()
        logger.info(f"Added MACD ({fast}, {slow}, {signal})")
        return self

    def add_bollinger_bands(self, period=20, std_factor=2):
        sma = self.df['Close'].rolling(window=period).mean()
        std = self.df['Close'].rolling(window=period).std()
        self.df['BB_upper'] = sma + std_factor * std
        self.df['BB_lower'] = sma - std_factor * std
        logger.info(f"Added Bollinger Bands (period={period}, std_factor={std_factor})")
        return self

    def add_returns(self):
        self.df['DailyRet'] = self.df['Close'].pct_change()
        self.df['Volatility'] = self.df['DailyRet'].rolling(10).std()
        logger.info("Added Daily Returns and Volatility")
        return self

    def get_features(self):
        self.df.dropna(inplace=True)
        return self.df


# ================================
# Example usage
# ================================
if __name__ == "__main__":
    from src.data_loader.data_loader import DataLoader

    dl = DataLoader()
    df = dl.fetch_data("RELIANCE.NS", start="2023-01-01")
    fe = FeatureEngineer(df)
    df_feat = fe.add_moving_averages([10, 50]).add_rsi().add_macd().add_bollinger_bands().add_returns().get_features()
    print(df_feat.head())
