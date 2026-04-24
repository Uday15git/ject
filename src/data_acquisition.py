import yfinance as yf
import pandas as pd
from newsapi import NewsApiClient
import os
from datetime import datetime, timedelta

def get_stock_data(ticker, start_date, end_date, max_items=100):
    """
    Fetch historical stock data using yfinance, limited to max_items rows.
    """
    data = yf.download(ticker, start=start_date, end=end_date)
    return data.head(max_items)

def get_news_data(api_key, ticker, start_date, end_date, max_items=100):
    """
    Fetch news headlines using NewsAPI.
    Note: Requires API key from newsapi.org
    """
    newsapi = NewsApiClient(api_key=api_key)
    query = f"{ticker} stock"
    all_articles = []
    current_date = datetime.strptime(start_date, '%Y-%m-%d')
    end_dt = datetime.strptime(end_date, '%Y-%m-%d')

    while current_date < end_dt and len(all_articles) < max_items:
        from_date = current_date.strftime('%Y-%m-%d')
        to_date = (current_date + timedelta(days=30)).strftime('%Y-%m-%d') if current_date + timedelta(days=30) < end_dt else end_date

        articles = newsapi.get_everything(q=query,
                                          from_param=from_date,
                                          to=to_date,
                                          language='en',
                                          sort_by='relevancy',
                                          page_size=100)
        all_articles.extend(articles['articles'])
        current_date += timedelta(days=30)

    all_articles = all_articles[:max_items]
    news_df = pd.DataFrame(all_articles)
    if not news_df.empty:
        news_df['publishedAt'] = pd.to_datetime(news_df['publishedAt'])
        news_df = news_df[['publishedAt', 'title', 'description']]
        news_df.columns = ['date', 'headline', 'description']
    return news_df

if __name__ == "__main__":
    # Example usage
    ticker = 'AAPL'
    start = '2023-01-01'
    end = '2023-12-31'
    stock_data = get_stock_data(ticker, start, end)
    stock_data.to_csv('data/stock_data.csv')

    # For news, need API key
    # api_key = os.getenv('NEWS_API_KEY')
    # news_data = get_news_data(api_key, ticker, start, end)
    # news_data.to_csv('data/news_data.csv')