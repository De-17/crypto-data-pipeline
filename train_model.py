import pandas as pd
from sklearn.ensemble import IsolationForest
import joblib
import requests
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)

def get_historical_data(symbol, interval='1d', limit=1000):
    """Fetches historical cryptocurrency data from Binance."""
    URL = "https://api.binance.com/api/v3/klines"
    params = {
        'symbol': symbol,
        'interval': interval,
        'limit': limit
    }
    try:
        response = requests.get(URL, params=params)
        response.raise_for_status()  # Raise an exception for bad status codes
        data = response.json()
        df = pd.DataFrame(data, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume', 'close_time',
                                         'quote_asset_volume', 'number_of_trades', 'taker_buy_base_asset_volume',
                                         'taker_buy_quote_asset_volume', 'ignore'])
        df['close'] = pd.to_numeric(df['close'])
        return df[['close']]
    except requests.exceptions.RequestException as e:
        logging.error(f"Error fetching historical data: {e}")
        return pd.DataFrame()


def train_and_save_model(data, model_path='isolation_forest_model.joblib'):
    """Trains an Isolation Forest model and saves it to a file."""
    if data.empty:
        logging.warning("Data is empty, skipping model training.")
        return

    model = IsolationForest(contamination=0.01, random_state=42) # contamination is the expected proportion of anomalies
    model.fit(data)
    joblib.dump(model, model_path)
    logging.info(f"Model trained and saved to {model_path}")


if __name__ == "__main__":
    btc_data = get_historical_data('BTCUSDT')
    if not btc_data.empty:
        train_and_save_model(btc_data)