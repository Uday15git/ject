# Stock Price Prediction with Late Fusion Model

This project implements a late fusion neural network for stock price prediction, combining numerical data (OHLCV with technical indicators) processed by an LSTM and textual data (news sentiment) processed by FinBERT.

## Architecture

- **Branch A (Numerical)**: LSTM/GRU processes sequences of historical prices and indicators.
- **Branch B (Textual)**: FinBERT converts news headlines to sentiment vectors.
- **Fusion**: Concatenated outputs pass through a Dense layer to predict next day's price or direction.

## Data Pipeline

- Stock data: yfinance or Alpha Vantage API
- News data: NewsAPI or Kaggle datasets
- Alignment: News from Day T predicts price at Day T+1

## Tech Stack

- Python 3.10+
- PyTorch
- Hugging Face Transformers (FinBERT)
- Pandas, NumPy
- Plotly
- ta (Technical Analysis)

## Setup

1. Install dependencies: `pip install -r requirements.txt`
2. Set NEWS_API_KEY environment variable for news data.
3. Run the notebook: `jupyter notebook notebooks/stock_prediction_demo.ipynb`

## Files

- `src/`: Source code
  - `data_acquisition.py`: Fetch stock and news data
  - `preprocessing.py`: Process and align data
  - `model.py`: Model definition
  - `train.py`: Training script
  - `backtest.py`: Backtesting simulation
  - `visualization.py`: Plotting functions
- `notebooks/`: Jupyter notebook demo
- `data/`: Data storage
- `models/`: Saved models

## Usage

1. Acquire data using `data_acquisition.py`
2. Preprocess with `preprocessing.py`
3. Train model with `train.py`
4. Backtest with `backtest.py`
5. Visualize results

## Deployment

### Local Web App
1. Install Streamlit: `pip install streamlit`
2. Run the app: `streamlit run app.py`
3. Open browser at http://localhost:8501

### Cloud Deployment
1. **Streamlit Cloud**:
   - Push to GitHub
   - Connect to Streamlit Cloud
   - Deploy automatically

2. **Heroku**:
   - Create `Procfile`: `web: streamlit run app.py --server.port $PORT --server.headless true`
   - Deploy via Heroku CLI

3. **Docker**:
   - Create Dockerfile:
     ```
     FROM python:3.10
     WORKDIR /app
     COPY requirements.txt .
     RUN pip install -r requirements.txt
     COPY . .
     CMD streamlit run app.py --server.port $PORT --server.headless true
     ```
   - Build and run with Docker

Note: For news data, obtain API key from newsapi.org.