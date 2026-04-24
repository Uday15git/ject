import plotly.graph_objects as go
import pandas as pd

def plot_stock_data(df):
    fig = go.Figure()
    fig.add_trace(go.Candlestick(x=df.index,
                                 open=df['Open'],
                                 high=df['High'],
                                 low=df['Low'],
                                 close=df['Close'],
                                 name='Candlestick'))
    fig.update_layout(title='Stock Price Candlestick Chart',
                      xaxis_title='Date',
                      yaxis_title='Price')
    fig.show()

if __name__ == "__main__":
    df = pd.read_csv('data/stock_data.csv', index_col=0, parse_dates=True)
    plot_stock_data(df)