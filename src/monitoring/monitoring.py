import pandas as pd
from loguru import logger
import numpy as np
from pathlib import Path
import smtplib
from email.message import EmailMessage

class Monitoring:
    """
    Performance monitoring for strategies:
    - Sharpe Ratio
    - Max Drawdown
    - Win Rate
    - Optional Email Alerts
    """

    def __init__(self, log_dir="logs", email_alerts=False, email_config=None):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.email_alerts = email_alerts
        self.email_config = email_config

    @staticmethod
    def sharpe_ratio(returns, annual_factor=252):
        return np.sqrt(annual_factor) * returns.mean() / returns.std()

    @staticmethod
    def max_drawdown(cum_returns):
        return (cum_returns.cummax() - cum_returns).max()

    @staticmethod
    def win_rate(returns):
        return (returns > 0).mean()

    def evaluate_strategy(self, df, strategy_col='StrategyRet', price_col='Close'):
        df = df.copy()
        df['Cumulative'] = (1 + df[strategy_col]).cumprod()
        sharpe = self.sharpe_ratio(df[strategy_col])
        max_dd = self.max_drawdown(df['Cumulative'])
        win = self.win_rate(df[strategy_col])
        metrics = {
            'sharpe': sharpe,
            'max_drawdown': max_dd,
            'win_rate': win
        }
        logger.info(f"Strategy Metrics | Sharpe: {sharpe:.2f} | Max Drawdown: {max_dd:.2f} | Win Rate: {win:.2%}")
        return metrics

    def send_email_alert(self, subject, message):
        if not self.email_alerts or not self.email_config:
            return
        try:
            msg = EmailMessage()
            msg.set_content(message)
            msg['Subject'] = subject
            msg['From'] = self.email_config['sender']
            msg['To'] = self.email_config['receiver']

            with smtplib.SMTP(self.email_config['smtp_server'], self.email_config['smtp_port']) as server:
                server.starttls()
                server.login(self.email_config['username'], self.email_config['password'])
                server.send_message(msg)
            logger.info(f"Email alert sent: {subject}")
        except Exception as e:
            logger.error(f"Failed to send email alert: {e}")


# ================================
# Example usage
# ================================
if __name__ == "__main__":
    from src.data_loader.data_loader import DataLoader
    from src.feature_engineering.feature_engineering import FeatureEngineer
    from src.strategy.strategy import MAStrategy
    from src.backtester.backtester import Backtester

    # Load data
    dl = DataLoader()
    df = dl.fetch_data("RELIANCE.NS", start="2023-01-01")

    # Feature engineering
    fe = FeatureEngineer(df)
    df_feat = fe.add_moving_averages([10,50]).add_rsi().add_macd().add_bollinger_bands().add_returns().get_features()

    # Generate signals
    ma = MAStrategy(short_window=10, long_window=50)
    df_feat = ma.generate_signals(df_feat)

    # Backtest
    bt = Backtester(df_feat, signal_col='Signal')
    df_results, _, _ = bt.run_backtest()

    # Monitoring
    monitor = Monitoring()
    metrics = monitor.evaluate_strategy(df_results)
    print(metrics)
