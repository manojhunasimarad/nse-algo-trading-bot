import pandas as pd
import numpy as np
from loguru import logger
from sklearn.ensemble import RandomForestClassifier

class MAStrategy:
    """
    Simple Moving Average Crossover Strategy.
    Buy when short MA > long MA, sell otherwise.
    """

    def __init__(self, short_window=10, long_window=50):
        self.short_window = short_window
        self.long_window = long_window

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df['MA_short'] = df['Close'].rolling(window=self.short_window).mean()
        df['MA_long'] = df['Close'].rolling(window=self.long_window).mean()
        df['Signal'] = np.where(df['MA_short'] > df['MA_long'], 1, 0)
        logger.info(f"Generated MA crossover signals ({self.short_window}, {self.long_window})")
        return df


class MLStrategy:
    """
    RandomForest-based ML strategy.
    Predict next day's direction based on features.
    """

    def __init__(self, features, n_estimators=100, random_state=42):
        self.features = features
        self.model = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)

    def train(self, df: pd.DataFrame, target='Target', train_size=0.8):
        df = df.dropna()
        X = df[self.features]
        y = df[target]
        split = int(len(df)*train_size)
        self.model.fit(X.iloc[:split], y.iloc[:split])
        logger.info(f"Trained RandomForest on {len(X.iloc[:split])} samples")

    def predict(self, df: pd.DataFrame) -> pd.Series:
        df = df.copy()
        df['ML_Signal'] = self.model.predict(df[self.features])
        logger.info(f"Generated ML signals for {len(df)} samples")
        return df['ML_Signal']


class RLStrategy:
    """
    Placeholder for RL agent strategy.
    To be implemented with PPO/DQN later.
    """
    def __init__(self):
        logger.info("RLStrategy initialized (placeholder)")

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        df = df.copy()
        df['RL_Signal'] = 0
        logger.info("Generated RL signals (placeholder zeros)")
        return df['RL_Signal']


# ================================
# Example usage
# ================================
if __name__ == "__main__":
    from src.data_loader.data_loader import DataLoader
    from src.feature_engineering.feature_engineering import FeatureEngineer

    dl = DataLoader()
    df = dl.fetch_data("RELIANCE.NS", start="2023-01-01")

    fe = FeatureEngineer(df)
    df_feat = fe.add_moving_averages([10,50]).add_rsi().add_macd().add_bollinger_bands().add_returns().get_features()

    # MA Strategy
    ma = MAStrategy(short_window=10, long_window=50)
    df_ma = ma.generate_signals(df_feat)
    print(df_ma[['Close', 'MA_short', 'MA_long', 'Signal']].tail())

    # ML Strategy
    features = ['MA10', 'MA50', 'RSI']
    df_feat['Target'] = (df_feat['DailyRet'].shift(-1) > 0).astype(int)
    ml = MLStrategy(features=features)
    ml.train(df_feat)
    df_feat['ML_Signal'] = ml.predict(df_feat)
    print(df_feat[['Close', 'ML_Signal']].tail())

    # RL Strategy placeholder
    rl = RLStrategy()
    df_feat['RL_Signal'] = rl.generate_signals(df_feat)
