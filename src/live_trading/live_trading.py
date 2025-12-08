from fyers_apiv3 import fyersModel
from loguru import logger
from pathlib import Path
import yaml

class LiveTrading:
    """
    Live/Paper trading wrapper for Fyers API.
    Executes signals and manages SL/TP orders.
    """

    def __init__(self, config_path="configs/config.yaml"):
        # Load API config
        self.config = self._load_config(config_path)
        self.client_id = self.config['api']['fyers']['client_id']
        self.secret_key = self.config['api']['fyers']['secret_key']
        self.redirect_uri = self.config['api']['fyers']['redirect_uri']
        self.access_token = self.config['api']['fyers'].get('access_token')
        self.fyers = None
        self._connect()

    def _load_config(self, path):
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"{path} does not exist")
        with open(path, 'r') as f:
            cfg = yaml.safe_load(f)
        return cfg

    def _connect(self):
        try:
            if self.access_token:
                self.fyers = fyersModel.FyersModel(client_id=self.client_id, token=self.access_token)
                logger.info("Connected to Fyers API using existing access token")
            else:
                logger.warning("Access token missing. Manual login required.")
        except Exception as e:
            logger.error(f"Failed to connect to Fyers API: {e}")

    def place_order(self, symbol, qty, side, order_type=2, product_type="CNC", stop_loss=None, limit_price=None):
        """
        Place order on Fyers
        side: 1=buy, -1=sell
        order_type: 2=limit, 4=SL
        """
        order = {
            "symbol": symbol,
            "qty": qty,
            "side": side,
            "type": order_type,
            "productType": product_type,
            "validity": "DAY"
        }
        if stop_loss:
            order['stopPrice'] = stop_loss
        if limit_price:
            order['limitPrice'] = limit_price

        try:
            resp = self.fyers.place_order(order)
            logger.info(f"Placed order: {resp}")
            return resp
        except Exception as e:
            logger.error(f"Order placement failed: {e}")
            return None

    def get_quote(self, symbol):
        try:
            quote = self.fyers.quotes({"symbols": symbol})
            ltp = quote[0]['v']['lp']
            logger.info(f"{symbol} LTP: {ltp}")
            return ltp
        except Exception as e:
            logger.error(f"Failed to fetch quote for {symbol}: {e}")
            return None

    def calculate_position_size(self, capital, price, pct=0.2):
        qty = int((capital * pct) / price)
        logger.info(f"Calculated position size: {qty} shares at {price}")
        return qty


# ================================
# Example usage
# ================================
if __name__ == "__main__":
    trader = LiveTrading()
    ltp = trader.get_quote("NSE:RELIANCE-EQ")
    if ltp:
        qty = trader.calculate_position_size(capital=100000, price=ltp, pct=0.2)
        # Example Buy order
        resp = trader.place_order("NSE:RELIANCE-EQ", qty=qty, side=1)
