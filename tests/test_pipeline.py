import pytest
import numpy as np
import pandas as pd
import torch
from src.feature_engine import FeatureEngine
from src.model import TimeSeriesTransformer
from src.config import settings

def test_feature_engine():
    # Create dummy stock data
    dates = pd.date_range(start="2023-01-01", periods=100)
    df = pd.DataFrame({'Close': np.random.rand(100) * 100}, index=dates)
    
    df_transformed = FeatureEngine.add_technical_indicators(df)
    
    assert 'RSI' in df_transformed.columns
    assert 'MACD' in df_transformed.columns
    assert not df_transformed.isnull().values.any() # Should handle NaNs

def test_model_forward_pass():
    # Test if model handles the input shape correctly
    batch_size = 2
    seq_len = settings.LOOKBACK_WINDOW
    features = 5 # Close, Returns, MACD, RSI, BB
    
    model = TimeSeriesTransformer(input_dim=features)
    dummy_input = torch.randn(batch_size, seq_len, features)
    
    output = model(dummy_input)
    
    # Expect output shape [batch_size, 1]
    assert output.shape == (batch_size, 1)

def test_inference_logic():
    # Ensure no crashes in the loop logic
    pass
