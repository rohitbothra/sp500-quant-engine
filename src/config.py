from pydantic import Field
from pydantic_settings import BaseSettings
import torch

class Settings(BaseSettings):
    # Data
    TICKER: str = Field(default="^GSPC", description="Symbol to forecast")
    START_DATE: str = "1990-01-01"
    LOOKBACK_WINDOW: int = 60
    FORECAST_HORIZON_YEARS: int = 5
    
    # Model Architecture
    D_MODEL: int = 128
    N_HEAD: int = 4
    NUM_LAYERS: int = 3
    DROPOUT: float = 0.1
    
    # Training
    BATCH_SIZE: int = 32
    EPOCHS: int = 50
    LEARNING_RATE: float = 1e-4
    DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"
    MODEL_PATH: str = "quant_model.pth"

    class Config:
        env_file = ".env"

settings = Settings()
