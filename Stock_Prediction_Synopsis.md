# Stock Prediction with Late Fusion Model
## Detailed Project Synopsis

---

## Overview

This project implements a **late-fusion deep learning architecture** for stock price prediction that combines numerical time-series data with sentiment-aware signals. The system uses a 30-day rolling window of technical indicators fed through an LSTM encoder, fused with news sentiment scores from a FinBERT model, to predict the next trading day's close price.

---

## Project Structure

```
stoc/
├── data/                          # Data storage
│   ├── stock_data.csv            # 250 trading days of OHLCV
│   ├── news_data.csv             # 365 news headlines & descriptions
│   ├── X_num.npy                 # Preprocessed numerical sequences (187, 30, 9)
│   ├── y.npy                     # Scaled target close prices (187,)
│   ├── X_text.npy                # Sentiment encodings (187,)
│   ├── current_prices.npy        # Raw current close prices (187,)
│   └── y_raw.npy                 # Raw target close prices (187,)
│
├── models/                        # Model checkpoints & scalers
│   ├── model.pth                 # Trained SimpleLateFusionModel weights
│   └── scalers.joblib            # Feature & target StandardScalers
│
├── src/
│   ├── data_acquisition.py       # yfinance & newsapi integration
│   ├── preprocessing.py          # Technical indicators, sentiment scoring, scaling
│   ├── model.py                  # SimpleLateFusionModel architecture
│   ├── train.py                  # Training pipeline with 100 epochs
│   └── backtest.py               # Backtesting with adjustable threshold
│
├── notebooks/
│   └── stock_prediction_demo.ipynb  # Interactive demo notebook
│
└── app.py                        # Streamlit web interface
```

---

## Technical Architecture

### Model: SimpleLateFusionModel

**Numerical Branch (LSTM):**
- Input: `(batch, 30, 9)` scaled features
- LSTM: `9 → 64` hidden, 2 layers
- Take last hidden state: `(batch, 64)`
- FC: `64 → 32` (ReLU)

**Text Branch (Sentiment):**
- Input: `(batch, 1)` encoded sentiment `[-1, 0, 1]`
- FC: `1 → 32` (ReLU)

**Fusion Layer:**
- Concatenate: `[num_out(32), text_out(32)] → (batch, 64)`
- FC: `64 → 1` (regression output, scaled)

**Output:** Predicted next-day close price (scaled)

### Feature Engineering

**Numerical Features** (9 total):
- Open, High, Low, Close, Volume
- RSI (Relative Strength Index)
- MACD (Moving Average Convergence Divergence)
- Bollinger Bands Upper & Lower

**Text Branch:**
- News headlines processed with FinBERT fine-tuned on financial sentiment
- Sentiment encoded as: `+1` (positive), `0` (neutral), `-1` (negative)

### Data Preprocessing & Scaling

**Target Scaler (StandardScaler):**
- Fits on raw close prices
- Transforms training targets to zero-mean, unit-variance
- Used to inverse-transform predictions back to raw price scale

**Feature Scaler (StandardScaler):**
- Fits on raw numerical features (Open, High, Low, Close, Volume, RSI, MACD, BB_upper, BB_lower)
- Applied to 30-day sequences before LSTM input

**Sequence Construction:**
- 30-day rolling windows extract temporal patterns
- Each sequence: `(30 timesteps, 9 features)`
- Target: close price at position `i+1`

---

## Training & Evaluation

### Dataset
- **Raw data:** 250 stock rows + 365 news rows
- **After alignment & cleaning:** 187 valid training sequences
- **Train/validation split:** Full dataset used for training (no explicit holdout)

### Training Configuration
- **Optimizer:** Adam (lr=0.001)
- **Loss:** MSE (Mean Squared Error)
- **Epochs:** 100
- **Batch size:** 32
- **Final training loss:** ~0.0113

### Model Performance (on 187 sequences)
- **Direction accuracy:** ~70.6% (predicts whether price goes up/down correctly)
- **MAE (Mean Absolute Error):** Varies with data; typically $0.80–$2.00 on recent data
- **Buy & Hold baseline:** Varies; comparison metric available in backtest

---

## Backtesting Strategy

### Buy/Sell Rules

```python
if predicted_price > current_price × (1 + threshold):
    BUY: invest entire balance
    
elif predicted_price < current_price × (1 - threshold):
    SELL: exit all positions
    
else:
    HOLD: no action
```

### Threshold Tuning
- **Default:** 0.001 (0.1%)
- **Adjustable via Streamlit slider:** 0.0 to 0.05
- **Lower threshold → more frequent trades**

**Trade results at key thresholds:**
- `threshold=0.0`: 66 trades, final balance $18,961.78
- `threshold=0.001`: 54 trades, final balance $19,544.90
- `threshold=0.005`: 24 trades, final balance $18,212.84

### Metrics Tracked
- Final account balance (vs. initial $10,000)
- Buy & Hold baseline comparison
- Number of trades executed
- Direction accuracy on holdout period
- First 10 trades log (entry step, action, shares, price)

---

## Streamlit Web Application

### Features
1. **Stock Ticker Input:** Real-time data fetched via yfinance
2. **Threshold Slider:** Adjustable buy/sell signal sensitivity
3. **Single-Day Prediction:**
   - Current price, predicted price, predicted delta (%)
   - Trading signal (Buy/Sell/Hold)
4. **Chart:** Actual vs predicted close prices over the retrieved period
5. **Recent MAE:** Model accuracy metric on historical data
6. **Historical Backtest:**
   - Final balance, buy & hold balance, trades, direction accuracy
   - Trade log display (first 10 trades)

### Runtime
- **Data fetch:** ~5–10 seconds (yfinance)
- **Preprocessing:** ~2–3 seconds (technical indicators, scaler application)
- **Inference loop:** <1 second (187 sequences through model)
- **Total UI response:** ~10–15 seconds per ticker

---

## Key Implementation Decisions

1. **Late Fusion over Early/Hybrid:**
   - Branches learn independently, then combine high-level representations
   - Sentiment acts as a gate/modifier rather than a raw feature

2. **Scaled vs. Raw Prediction:**
   - Train on scaled targets (better numerical stability, faster convergence)
   - Inverse-transform predictions to raw price units for trading decisions

3. **30-Day Window:**
   - Balances temporal context (captures trends, seasonality)
   - Reduces sequence length complexity vs. longer windows

4. **Dummy Sentiment in Live App:**
   - App uses neutral sentiment (0.0) for forward predictions
   - Training data uses FinBERT; live app would need real news integration

5. **Threshold-Based Trading:**
   - Simple, interpretable rule
   - Adjustable sensitivity allows exploration of risk/reward tradeoffs

---

## Known Limitations & Future Work

### Current Limitations
- **Small dataset:** 187 sequences may lead to overfitting
- **No train/test split:** Model evaluated on same data it was trained on
- **Static sentiment:** App uses neutral sentiment; real news sentiment integration pending
- **Single stock:** Trained only on one ticker; generalization untested
- **No transaction costs:** Backtest ignores commissions, slippage

### Recommended Improvements
- **Data augmentation:** Fetch more years of historical data
- **Train/validation split:** Proper cross-validation or time-series walk-forward validation
- **Real news pipeline:** Integrate live news API with sentiment scoring
- **Multi-stock support:** Retrain on multiple tickers or use transfer learning
- **Ensemble methods:** Combine with other models (Random Forest, XGBoost, attention)
- **Hyperparameter tuning:** Grid/Bayesian search on LSTM layers, learning rate, etc.
- **Risk management:** Add stop-loss, position sizing, portfolio optimization

---

## How to Use

### Training (from scratch)
```bash
python src/train.py
```
Runs preprocessing + training, saves `models/model.pth` and `models/scalers.joblib`

### Running the App
```bash
streamlit run app.py
```
Opens interactive UI at `http://localhost:8501`

### Backtesting (standalone)
```bash
python src/backtest.py
```
Runs on saved `data/` and `models/`, prints final balance, accuracy, trade count

---

## Dependencies

- `torch >= 2.0.0` – Deep learning
- `transformers >= 4.21.0` – FinBERT model
- `yfinance >= 0.2.0` – Stock data
- `newsapi-python >= 0.2.0` – News data (not actively used in app)
- `pandas >= 1.5.0` – Data manipulation
- `numpy >= 1.21.0` – Numerical arrays
- `ta >= 0.10.0` – Technical indicators
- `scikit-learn >= 1.0.0` – Scalers
- `joblib >= 1.0.0` – Model serialization
- `streamlit >= 1.0.0` – Web UI
- `plotly >= 5.0.0` – Charting (optional)

---

## Summary

This project demonstrates a **multi-modal deep learning approach** to stock price forecasting, combining recurrent neural networks for temporal patterns with transformer-based sentiment analysis. The late-fusion architecture allows both modalities to contribute independently before making a joint prediction. The Streamlit interface provides an interactive platform for testing the model on live stock data and evaluating trading strategies via backtesting with adjustable buy/sell thresholds.

---

**Project Date:** April 2026  
**Status:** Complete with Streamlit UI and Backtesting Integration
