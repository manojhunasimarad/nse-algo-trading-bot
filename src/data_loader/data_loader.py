import os
from pathlib import Path
import pandas as pd
import yfinance as yf
from loguru import logger
import pickle

class DataLoader:
    """
    DataLoader for fetching historical stock data using yfinance
    and caching it locally.
    """

    def __init__(self, data_dir="data/raw", cache_dir="data/cache"):
        self.data_dir = Path(data_dir)
        self.cache_dir = Path(cache_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def fetch_data(self, symbol: str, start: str = "2020-01-01", end: str = None, interval: str = "1d", use_cache: bool = True) -> pd.DataFrame:
        """
        Fetch historical data for a given symbol.
        :param symbol: Stock symbol (e.g., "RELIANCE.NS")
        :param start: Start date (YYYY-MM-DD)
        :param end: End date (YYYY-MM-DD)
        :param interval: Data interval (1d, 1h, 5m)
        :param use_cache: Whether to use cached data
        :return: pd.DataFrame with OHLCV
        """
        cache_file = self.cache_dir / f"{symbol}_{interval}.pkl"

        # Try cache
        if use_cache and cache_file.exists():
            try:
                df = pd.read_pickle(cache_file)
                logger.info(f"Loaded {symbol} data from cache")
                return df
            except Exception as e:
                logger.warning(f"Failed to load cache for {symbol}: {e}")

        # Fetch from yfinance
        try:
            df = yf.download(symbol, start=start, end=end, interval=interval, auto_adjust=True)
            if df.empty:
                raise ValueError(f"No data returned for {symbol}")
            df.reset_index(inplace=True)
            df.to_pickle(cache_file)
            logger.info(f"Fetched and cached data for {symbol}")
            return df
        except Exception as e:
            logger.error(f"Error fetching data for {symbol}: {e}")
            return pd.DataFrame()

    def load_multiple(self, symbols: list, **kwargs) -> dict:
        """
        Load multiple symbols at once.
        Returns a dict: {symbol: DataFrame}
        """
        data = {}
        for sym in symbols:
            df = self.fetch_data(sym, **kwargs)
            if not df.empty:
                data[sym] = df
        return data


# Example usage
if __name__ == "__main__":
    dl = DataLoader()
    df = dl.fetch_data("RELIANCE.NS", start="2023-01-01")
    print(df.head())
