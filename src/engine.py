import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
import logging
from torch.utils.data import DataLoader as TorchLoader, TensorDataset

from .config import settings
from .model import TimeSeriesTransformer
from .feature_engine import FeatureEngine

logger = logging.getLogger(__name__)

class ForecastEngine:
    def __init__(self):
        self.model = None
        self.scaler = None
        self.device = torch.device(settings.DEVICE)
        
    def train(self, X, y, input_dim):
        self.model = TimeSeriesTransformer(input_dim).to(self.device)
        
        # Validation Split
        split_idx = int(len(X) * 0.8)
        X_train, X_val = torch.FloatTensor(X[:split_idx]), torch.FloatTensor(X[split_idx:])
        y_train, y_val = torch.FloatTensor(y[:split_idx]), torch.FloatTensor(y[split_idx:])
        
        train_loader = TorchLoader(TensorDataset(X_train, y_train), batch_size=settings.BATCH_SIZE, shuffle=True)
        
        criterion = nn.MSELoss()
        optimizer = optim.AdamW(self.model.parameters(), lr=settings.LEARNING_RATE)
        
        logger.info("Starting training...")
        self.model.train()
        
        for epoch in range(settings.EPOCHS):
            total_loss = 0
            for batch_X, batch_y in train_loader:
                batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)
                
                optimizer.zero_grad()
                output = self.model(batch_X)
                loss = criterion(output.squeeze(), batch_y)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            
            if (epoch + 1) % 10 == 0:
                logger.info(f"Epoch {epoch+1} | Avg Loss: {total_loss/len(train_loader):.6f}")

    def predict_future(self, df_history: pd.DataFrame, scaler, days: int):
        """
        Production-Grade Inference with Dynamic Feature Recalculation
        """
        self.model.eval()
        
        # We need a running history of prices to recalculate indicators
        # Start with the real history
        running_history_df = df_history.copy()
        
        predictions = []
        
        logger.info(f"Forecasting {days} days autoregressively...")
        
        for _ in range(days):
            # 1. Re-calculate indicators on the growing history
            # In production, optimize this to only calc the tail, 
            # but for accuracy we do full recalc here.
            df_features = FeatureEngine.add_technical_indicators(running_history_df)
            
            # 2. Get last window
            last_window_raw = df_features.tail(settings.LOOKBACK_WINDOW).values
            
            # 3. Scale
            last_window_scaled = scaler.transform(last_window_raw)
            tensor_in = torch.FloatTensor(last_window_scaled).unsqueeze(0).to(self.device)
            
            # 4. Predict
            with torch.no_grad():
                pred_scaled = self.model(tensor_in).item()
            
            # 5. Inverse Scale (Trick: we need to inverse just the Close price)
            # We create a dummy row with the predicted scaled close and zeros for others
            dummy_row = np.zeros((1, last_window_raw.shape[1]))
            dummy_row[0, 0] = pred_scaled
            pred_actual = scaler.inverse_transform(dummy_row)[0, 0]
            
            predictions.append(pred_actual)
            
            # 6. Append prediction to running history to impact next step's indicators
            next_date = running_history_df.index[-1] + pd.Timedelta(days=1)
            new_row = pd.DataFrame({'Close': [pred_actual]}, index=[next_date])
            running_history_df = pd.concat([running_history_df, new_row])
            
        return predictions, running_history_df.index[-days:]
