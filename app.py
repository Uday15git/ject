import streamlit as st
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import yfinance as yf
import ta
import joblib
from datetime import datetime, timedelta
from src.backtest import backtest


class LateFusionModel(nn.Module):
    def __init__(self, num_features, hidden_size=64, num_layers=2):
        super(LateFusionModel, self).__init__()
        self.lstm = nn.LSTM(num_features, hidden_size, num_layers, batch_first=True)
        self.lstm_fc = nn.Linear(hidden_size, 32)
        self.text_fc = nn.Linear(1, 32)
        self.fusion_fc = nn.Linear(64, 1)

    def forward(self, num_input, sentiment):
        lstm_out, _ = self.lstm(num_input)
        lstm_out = lstm_out[:, -1, :]
        num_out = torch.relu(self.lstm_fc(lstm_out))
        text_out = torch.relu(self.text_fc(sentiment.unsqueeze(-1).float()))
        fused = torch.cat((num_out, text_out), dim=1)
        output = self.fusion_fc(fused)
        return output


def load_scalers(path='models/scalers.joblib'):
    try:
        return joblib.load(path)
    except Exception:
        return None


def load_model(path='models/model.pth'):
    model = LateFusionModel(num_features=9)
    try:
        model.load_state_dict(torch.load(path, map_location='cpu'))
        model.eval()
        return model
    except Exception:
        return None


def prepare_history_sequences(data, scalers):
    features = ['Open', 'High', 'Low', 'Close', 'Volume', 'RSI', 'MACD', 'BB_upper', 'BB_lower']
    seq_data = data[features].values.astype(np.float32)
    scaled_seq = scalers['feature_scaler'].transform(seq_data)

    X_num = []
    X_text = []
    current_prices = []
    y_raw = []
    for i in range(30, len(scaled_seq)):
        X_num.append(scaled_seq[i-30:i])
        X_text.append(0.0)
        current_prices.append(float(data['Close'].iloc[i-1]))
        y_raw.append(float(data['Close'].iloc[i]))

    return np.array(X_num), np.array(X_text, dtype=np.float32), np.array(current_prices, dtype=np.float32), np.array(y_raw, dtype=np.float32)


scalers = load_scalers()
model = load_model()

st.title('Stock Price Prediction with Late Fusion Model')
st.write('This app predicts the next trading day close price using a 30-day feature window.')

if model is None or scalers is None:
    st.warning('Model or scaler data not found. Run training first to generate models/scalers.')

ticker = st.text_input('Enter Stock Ticker (e.g., AAPL)', 'AAPL')
threshold = st.slider('Prediction threshold for trading signal', 0.0, 0.05, 0.001, step=0.0005)

if st.button('Predict'):
    if model is None or scalers is None:
        st.error('Model or scaler files are missing. Please train the model first.')
    else:
        try:
            end_date = datetime.now()
            start_date = end_date - timedelta(days=180)
            with st.spinner('Fetching recent stock data...'):
                data = yf.download(ticker, start=start_date, end=end_date, progress=False)

            if isinstance(data.columns, pd.MultiIndex):
                data.columns = data.columns.droplevel(1)

            data = data[['Open', 'High', 'Low', 'Close', 'Volume']].copy()
            data['RSI'] = ta.momentum.RSIIndicator(data['Close'], window=14).rsi()
            macd = ta.trend.MACD(data['Close'])
            data['MACD'] = macd.macd()
            bb = ta.volatility.BollingerBands(data['Close'], window=20)
            data['BB_upper'] = bb.bollinger_hband()
            data['BB_lower'] = bb.bollinger_lband()
            data.dropna(inplace=True)

            if len(data) < 30:
                st.error(f'Insufficient data: only {len(data)} rows after preprocessing. Need at least 30 rows.')
            else:
                features = ['Open', 'High', 'Low', 'Close', 'Volume', 'RSI', 'MACD', 'BB_upper', 'BB_lower']
                seq_data = data[features].tail(30).values.astype(np.float32)
                seq_scaled = scalers['feature_scaler'].transform(seq_data)
                seq_tensor = torch.tensor(seq_scaled.reshape(1, 30, 9), dtype=torch.float32)
                sentiment = torch.tensor([0.0], dtype=torch.float32)

                with torch.no_grad():
                    pred_scaled = model(seq_tensor, sentiment).cpu().numpy()
                predicted_price = float(scalers['target_scaler'].inverse_transform(pred_scaled.reshape(-1, 1))[0, 0])
                current_price = float(data['Close'].iloc[-1])

                st.success('Prediction Complete!')
                gain_pct = (predicted_price - current_price) / current_price
                signal = 'Buy' if predicted_price > current_price * (1 + threshold) else 'Sell' if predicted_price < current_price * (1 - threshold) else 'Hold'

                col1, col2, col3, col4 = st.columns(4)
                col1.metric('Current Price', f'${current_price:.2f}')
                col2.metric('Predicted Price', f'${predicted_price:.2f}')
                col3.metric('Predicted Delta', f'{gain_pct:.2%}')
                col4.metric('Trading Signal', signal)

                actuals = []
                preds = []
                dates = []
                for idx in range(30, len(data)):
                    window = data[features].iloc[idx - 30:idx].values.astype(np.float32)
                    scaled_window = scalers['feature_scaler'].transform(window)
                    with torch.no_grad():
                        pred_step = model(torch.tensor(scaled_window.reshape(1, 30, 9), dtype=torch.float32), torch.tensor([0.0], dtype=torch.float32)).cpu().numpy()
                    raw_pred = float(scalers['target_scaler'].inverse_transform(pred_step.reshape(-1, 1))[0, 0])
                    actuals.append(float(data['Close'].iloc[idx]))
                    preds.append(raw_pred)
                    dates.append(data.index[idx])

                if len(actuals) > 0:
                    chart_df = pd.DataFrame({'Actual': actuals, 'Predicted': preds}, index=dates)
                    st.subheader('Recent Actual vs Predicted Close')
                    st.line_chart(chart_df)
                    mae = np.mean(np.abs(np.array(actuals) - np.array(preds)))
                    st.metric('Recent MAE', f'${mae:.2f}')

                    X_num_hist, X_text_hist, current_prices_hist, y_raw_hist = prepare_history_sequences(data, scalers)
                    if len(X_num_hist) > 0:
                        bt_results = backtest(
                            model,
                            X_num_hist,
                            X_text_hist,
                            current_prices_hist,
                            y_raw_hist,
                            target_scaler=scalers['target_scaler'],
                            initial_balance=10000,
                            threshold=threshold,
                        )
                        st.subheader('Historical Backtest Summary')
                        st.metric('Final Balance', f'${bt_results["final_balance"]:.2f}')
                        st.metric('Buy & Hold', f'${bt_results["buy_and_hold_balance"]:.2f}')
                        st.metric('Trades Executed', f'{bt_results["trades"]}')
                        st.metric('Direction Accuracy', f'{bt_results["direction_accuracy"]:.2%}')

                        if len(bt_results['trade_log']) > 0:
                            trade_df = pd.DataFrame(bt_results['trade_log'], columns=['Step', 'Action', 'Shares', 'Price'])
                            st.write('First 10 trades:')
                            st.dataframe(trade_df.head(10))
                    else:
                        st.info('Not enough historical rows to backtest on the retrieved data.')

        except Exception as e:
            st.error(f'Error during prediction: {e}')
