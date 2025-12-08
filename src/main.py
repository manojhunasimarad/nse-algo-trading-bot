import yaml
from pathlib import Path
from loguru import logger

# Import project modules
from src.data_loader.data_loader import DataLoader
from src.feature_engineering.feature_engineering import FeatureEngineer
from src.strategy.strategy import MAStrategy, MLStrategy, RLStrategy
from src.backtester.backtester import Backtester
from src.model_training.model_training import ModelTrainer
from src.live_trading.live_trading import LiveTrading
from src.monitoring.monitoring import Monitoring

def load_config(config_path="configs/config.yaml"):
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")
    with open(path, 'r') as f:
        config = yaml.safe_load(f)
    return config

def main():
    # ------------------------------
    # Load config
    # ------------------------------
    config = load_config()
    mode = config['project']['mode']
    symbols = config['data']['symbols']
    interval = config['data']['interval']
    lookback_days = config['data']['lookback_days']

    logger.info(f"Starting NSE Algo Trading Bot in {mode} mode for symbols: {symbols}")

    # ------------------------------
    # Data Fetch
    # ------------------------------
    dl = DataLoader()
    data_dict = dl.load_multiple(symbols, start=f"2023-01-01", interval=interval)

    # ------------------------------
    # Feature Engineering
    # ------------------------------
    fe_dict = {}
    for sym, df in data_dict.items():
        fe = FeatureEngineer(df)
        df_feat = fe.add_moving_averages([10,50]).add_rsi().add_macd().add_bollinger_bands().add_returns().get_features()
        fe_dict[sym] = df_feat

    # ------------------------------
    # Strategy
    # ------------------------------
    strategy_type = config['strategy']['type']
    signals_dict = {}
    for sym, df_feat in fe_dict.items():
        if strategy_type == 'ma':
            strat = MAStrategy(short_window=10, long_window=50)
            df_feat = strat.generate_signals(df_feat)
            signals_dict[sym] = df_feat
        elif strategy_type == 'ml':
            features = ['MA10','MA50','RSI']
            df_feat['Target'] = (df_feat['DailyRet'].shift(-1) > 0).astype(int)
            strat = MLStrategy(features=features)
            strat.train(df_feat)
            df_feat['Signal'] = strat.predict(df_feat)
            signals_dict[sym] = df_feat
        elif strategy_type == 'rl':
            strat = RLStrategy()
            df_feat['Signal'] = strat.generate_signals(df_feat)
            signals_dict[sym] = df_feat
        else:
            raise ValueError(f"Unknown strategy type: {strategy_type}")

    # ------------------------------
    # Backtesting
    # ------------------------------
    metrics_dict = {}
    for sym, df_signals in signals_dict.items():
        bt = Backtester(df_signals, signal_col='Signal')
        df_res, sharpe, max_dd = bt.run_backtest()
        bt.plot_results()
        metrics_dict[sym] = {'sharpe': sharpe, 'max_drawdown': max_dd}

    # ------------------------------
    # Monitoring
    # ------------------------------
    monitor = Monitoring()
    for sym, df_signals in signals_dict.items():
        monitor.evaluate_strategy(df_signals, strategy_col='Signal')

    # ------------------------------
    # Live Trading (optional)
    # ------------------------------
    if mode in ['paper','live']:
        trader = LiveTrading()
        capital = 100000
        for sym, df_signals in signals_dict.items():
            latest_signal = df_signals['Signal'].iloc[-1]
            ltp = trader.get_quote(f"NSE:{sym}")
            if latest_signal and ltp:
                qty = trader.calculate_position_size(capital, ltp)
                side = 1 if latest_signal == 1 else -1
                trader.place_order(f"NSE:{sym}", qty=qty, side=side)

if __name__ == "__main__":
    main()
