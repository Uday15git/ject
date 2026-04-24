import os
import pandas as pd
import numpy as np
from transformers import pipeline
import ta
from sklearn.preprocessing import StandardScaler
from joblib import dump, load

def calculate_technical_indicators(df):
    """
    Calculate RSI, MACD, Bollinger Bands.
    """
    df = df.copy()
    df['RSI'] = ta.momentum.RSIIndicator(df['Close']).rsi()
    macd = ta.trend.MACD(df['Close'])
    df['MACD'] = macd.macd()
    df['MACD_signal'] = macd.macd_signal()
    bb = ta.volatility.BollingerBands(df['Close'])
    df['BB_upper'] = bb.bollinger_hband()
    df['BB_lower'] = bb.bollinger_lband()
    return df

def get_sentiment_scores(headlines):
    """
    Use FinBERT for sentiment analysis.
    """
    sentiment_pipeline = pipeline("sentiment-analysis", model="ProsusAI/finbert")
    sentiments = []
    for headline in headlines:
        result = sentiment_pipeline(headline)[0]
        sentiments.append(result['label'])
    return sentiments

def align_data(stock_df, news_df):
    """
    Align news to next trading day.
    Assume news date is when published, align to next day.
    """
    stock_df = stock_df.reset_index()
    stock_df['Date'] = pd.to_datetime(stock_df['Date'])
    news_df['date'] = pd.to_datetime(news_df['date'])

    news_df = news_df.copy()
    news_df['sentiment'] = get_sentiment_scores(news_df['headline'].tolist())
    news_daily = news_df.groupby(news_df['date'].dt.date).agg(
        {'sentiment': lambda x: x.mode()[0] if not x.empty else 'neutral'}
    ).reset_index()
    news_daily['date'] = pd.to_datetime(news_daily['date'])

    stock_df['next_date'] = stock_df['Date'] + pd.Timedelta(days=1)
    merged = pd.merge(stock_df, news_daily, left_on='next_date', right_on='date', how='left')
    merged.loc[:, 'sentiment'] = merged['sentiment'].fillna('neutral')
    return merged

def save_scalers(feature_scaler, target_scaler, path='models/scalers.joblib'):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    dump({'feature_scaler': feature_scaler, 'target_scaler': target_scaler}, path)


def load_scalers(path='models/scalers.joblib'):
    return load(path)


def preprocess_data(stock_path, news_path, max_items=None, save_scalers_path='models/scalers.joblib'):
    """
    Load and preprocess data, return scaled sequences and raw prices.
    """
    stock_df = pd.read_csv(stock_path, index_col=0)
    if max_items is not None:
        stock_df = stock_df.head(max_items)
    stock_df = calculate_technical_indicators(stock_df)
    stock_df = stock_df.dropna()

    news_df = pd.read_csv(news_path)
    if max_items is not None:
        news_df = news_df.head(max_items)
    aligned_df = align_data(stock_df, news_df)

    sentiment_map = {'positive': 1, 'neutral': 0, 'negative': -1}
    aligned_df['sentiment_encoded'] = aligned_df['sentiment'].map(sentiment_map).fillna(0)

    features = ['Open', 'High', 'Low', 'Close', 'Volume', 'RSI', 'MACD', 'BB_upper', 'BB_lower']
    aligned_df = aligned_df.dropna(subset=features + ['sentiment_encoded'])
    aligned_df = aligned_df.reset_index(drop=True)

    raw_prices = aligned_df['Close'].values.astype(np.float32)

    target_scaler = StandardScaler()
    scaled_targets = target_scaler.fit_transform(raw_prices.reshape(-1, 1)).flatten()

    feature_scaler = StandardScaler()
    scaled_features = feature_scaler.fit_transform(aligned_df[features].values.astype(np.float32))
    aligned_df[features] = scaled_features

    sequence_length = 30
    sequences = []
    targets = []
    sentiments = []
    current_closes = []
    raw_targets = []

    for i in range(sequence_length, len(aligned_df)):
        seq = aligned_df[features].iloc[i-sequence_length:i].values
        target = scaled_targets[i]
        sent = aligned_df['sentiment_encoded'].iloc[i]
        current_close = raw_prices[i - 1]
        raw_target = raw_prices[i]

        sequences.append(seq)
        targets.append(target)
        sentiments.append(sent)
        current_closes.append(current_close)
        raw_targets.append(raw_target)

    if save_scalers_path:
        save_scalers(feature_scaler, target_scaler, save_scalers_path)

    return (
        np.array(sequences),
        np.array(targets),
        np.array(sentiments),
        np.array(current_closes),
        np.array(raw_targets),
        feature_scaler,
        target_scaler,
    )


if __name__ == "__main__":
    stock_path = 'data/stock_data.csv'
    news_path = 'data/news_data.csv'
    X_num, y, X_text, current_prices, y_raw, _, _ = preprocess_data(stock_path, news_path, max_items=None)
    np.save('data/X_num.npy', X_num)
    np.save('data/y.npy', y)
    np.save('data/X_text.npy', X_text)
    np.save('data/current_prices.npy', current_prices)
    np.save('data/y_raw.npy', y_raw)
