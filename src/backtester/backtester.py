import pandas as pd
import numpy as np
from loguru import logger

class Backtester:
    """
    Vectorized backtesting engine.
    Computes returns, cumulative PnL, Sharpe ratio, and simple metrics.
    """

    def __init__(self, df: pd.DataFrame, signal_col: str, price_col='Close', transaction_cost=0.0005):
        self.df = df.copy()
        self.signal_col = signal_col
        self.price_col = price_col
        self.transaction_cost = transaction_cost

    def run_backtest(self):
        df = self.df.copy()
        df['DailyRet'] = df[price_col].pct_change()
        # Strategy return: previous day signal * today's return
        df['StrategyRet'] = df[self.signal_col].shift(1) * df['DailyRet']
        # Apply transaction costs when signal changes
        df['SignalChange'] = df[self.signal_col].diff().abs()
        df['StrategyRet'] -= df['SignalChange'] * self.transaction_cost
        # Cumulative returns
        df['CumulativeBH'] = (1 + df['DailyRet']).cumprod()
        df['CumulativeStrat'] = (1 + df['StrategyRet']).cumprod()
        # Metrics
        sharpe = df['StrategyRet'].mean() / df['StrategyRet'].std() * np.sqrt(252)
        max_dd = (df['CumulativeStrat'].cummax() - df['CumulativeStrat']).max()
        logger.info(f"Backtest complete | Sharpe: {sharpe:.2f} | Max Drawdown: {max_dd:.2f}")
        return df, sharpe, max_dd

    def plot_results(self):
        import matplotlib.pyplot as plt
        df, _, _ = self.run_backtest()
        plt.figure(figsize=(12,6))
        plt.plot(df['CumulativeBH'], label='Buy & Hold')
        plt.plot(df['CumulativeStrat'], label='Strategy')
        plt.legend()
        plt.title('Backtest Results')
        plt.show()


# ================================
# Example usage
# ================================
if __name__ == "__main__":
    from src.data_loader.data_loader import DataLoader
    from src.feature_engineering.feature_engineering import FeatureEngineer
    from src.strategy.strategy import MAStrategy

    dl = DataLoader()
    df = dl.fetch_data("RELIANCE.NS", start="2023-01-01")

    fe = FeatureEngineer(df)
    df_feat = fe.add_moving_averages([10,50]).add_rsi().add_macd().add_bollinger_bands().add_returns().get_features()

    ma = MAStrategy(short_window=10, long_window=50)
    df_feat = ma.generate_signals(df_feat)

    bt = Backtester(df_feat, signal_col='Signal')
    df_results, sharpe, max_dd = bt.run_backtest()
    print(df_results[['Close','Signal','CumulativeBH','CumulativeStrat']].tail())
    bt.plot_results()
