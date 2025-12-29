# S&P 500 Quant Forecasting Engine

A production-grade, Transformer-based time-series forecasting engine designed for long-term equity price projection.

## Architecture
- **Model:** Custom Transformer Encoder (PyTorch)
- **Features:** Dynamic autoregressive recalculation of Alpha factors (RSI, MACD, Bollinger Bands).
- **Infrastructure:** Dockerized, Pydantic configuration, Pytest suite.

## Quick Start

1. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
