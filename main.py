import logging
import matplotlib.pyplot as plt
from src.data_loader import DataLoader
from src.engine import ForecastEngine
from src.config import settings

# Setup Logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def main():
    # 1. Load Data
    loader = DataLoader()
    df = loader.fetch_data()
    X, y = loader.create_sequences(df)
    
    # 2. Train
    engine = ForecastEngine()
    engine.scaler = loader.scaler # Share scaler
    engine.train(X, y, input_dim=X.shape[2])
    
    # 3. Forecast
    forecast_days = settings.FORECAST_HORIZON_YEARS * 252
    predictions, dates = engine.predict_future(df[['Close']], loader.scaler, days=forecast_days)
    
    # 4. Visualize & Save
    plt.figure(figsize=(10, 5))
    plt.plot(df.index[-200:], df['Close'].tail(200), label='History')
    plt.plot(dates, predictions, label='Forecast', color='red', linestyle='--')
    plt.title(f"Production Forecast: {settings.TICKER}")
    plt.savefig("forecast_result.png")
    logging.info("Forecast saved to forecast_result.png")

if __name__ == "__main__":
    main()
