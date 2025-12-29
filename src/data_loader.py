import yfinance as yf
import pandas as pd
import numpy as np
import logging
import time
from sklearn.preprocessing import MinMaxScaler
from .config import settings
from .feature_engine import FeatureEngine

logger = logging.getLogger(__name__)

class DataLoader:
    def __init__(self):
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.feature_columns = None

    def fetch_data(self, retries=3) -> pd.DataFrame:
        """Fetches data with retry logic for network stability."""
        for attempt in range(retries):
            try:
                logger.info(f"Fetching {settings.TICKER} (Attempt {attempt+1})...")
                df = yf.download(settings.TICKER, start=settings.START_DATE, progress=False)
                
                if df.empty:
                    raise ValueError("Empty dataset received.")
                
                # Feature Engineering
                df_features = FeatureEngine.add_technical_indicators(df)
                self.feature_columns = df_features.columns.tolist()
                return df_features
            
            except Exception as e:
                logger.error(f"Fetch failed: {e}")
                time.sleep(2)
        
        raise RuntimeError(f"Failed to fetch data after {retries} attempts.")

    def create_sequences(self, df: pd.DataFrame):
        data = df.values
        # Fit scaler on Training data only in real life, but for full history:
        data_scaled = self.scaler.fit_transform(data)
        
        X, y = [], []
        window = settings.LOOKBACK_WINDOW
        
        for i in range(window, len(data)):
            X.append(data_scaled[i-window:i])
            y.append(data_scaled[i, 0]) # Target: Close Price
            
        return np.array(X), np.array(y)
