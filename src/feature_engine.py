import pandas as pd
from ta.trend import MACD
from ta.momentum import RSIIndicator
from ta.volatility import BollingerBands

class FeatureEngine:
    """
    Centralizes all technical indicator logic to ensure consistency
    between historical training and live autoregressive inference.
    """
    
    @staticmethod
    def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        
        # 1. Returns (Stationarity helper)
        df['Returns'] = df['Close'].pct_change()
        
        # 2. MACD
        macd = MACD(close=df['Close'])
        df['MACD'] = macd.macd()
        
        # 3. RSI
        rsi = RSIIndicator(close=df['Close'])
        df['RSI'] = rsi.rsi()
        
        # 4. Bollinger Width
        bb = BollingerBands(close=df['Close'])
        df['BB_Width'] = bb.bollinger_wband()
        
        # Handle NaNs created by lags
        df.fillna(0, inplace=True)
        
        # Select features strictly
        return df[['Close', 'Returns', 'MACD', 'RSI', 'BB_Width']]
