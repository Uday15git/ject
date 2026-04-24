import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from joblib import load
from src.model import SimpleLateFusionModel


def backtest(model, X_num, X_text, current_prices, actual_prices, target_scaler=None, initial_balance=10000, threshold=0.001):
    """Backtest using the model's next-day close price prediction."""
    model.eval()
    predictions = []
    with torch.no_grad():
        for i in range(len(X_num)):
            num_input = torch.tensor(X_num[i:i+1], dtype=torch.float32)
            text_input = torch.tensor([X_text[i]], dtype=torch.float32)
            pred = model(num_input, text_input).cpu().numpy()
            predictions.append(pred)

    predictions = np.array(predictions).reshape(-1, 1)
    if target_scaler is not None:
        predictions = target_scaler.inverse_transform(predictions).flatten()
    else:
        predictions = predictions.flatten()

    balance = initial_balance
    position = 0
    trades = 0
    correct_directions = 0
    total_directions = 0
    trade_log = []

    for i in range(len(predictions)):
        current_price = float(current_prices[i])
        predicted_price = float(predictions[i])
        next_price = float(actual_prices[i])

        predicted_direction = np.sign(predicted_price - current_price)
        actual_direction = np.sign(next_price - current_price)
        if predicted_direction == actual_direction:
            correct_directions += 1
        total_directions += 1

        buy_signal = predicted_price > current_price * (1 + threshold)
        sell_signal = predicted_price < current_price * (1 - threshold)

        if buy_signal and balance >= current_price:
            shares = int(balance // current_price)
            if shares > 0:
                balance -= shares * current_price
                position += shares
                trades += 1
                trade_log.append((i, 'buy', shares, current_price))
        elif sell_signal and position > 0:
            balance += position * current_price
            trade_log.append((i, 'sell', position, current_price))
            position = 0
            trades += 1

    if position > 0:
        balance += position * float(actual_prices[-1])
        trade_log.append((len(predictions) - 1, 'sell_final', position, float(actual_prices[-1])))
        position = 0

    buy_and_hold_shares = int(initial_balance // float(current_prices[0]))
    buy_and_hold_balance = buy_and_hold_shares * float(actual_prices[-1]) + (initial_balance - buy_and_hold_shares * float(current_prices[0]))

    return {
        'final_balance': balance,
        'buy_and_hold_balance': buy_and_hold_balance,
        'initial_balance': initial_balance,
        'trades': trades,
        'direction_accuracy': correct_directions / total_directions if total_directions else 0.0,
        'trade_log': trade_log,
        'predictions': predictions,
    }


if __name__ == "__main__":
    from joblib import load as load_scalers

    model = SimpleLateFusionModel(num_features=9)
    model.load_state_dict(torch.load('models/model.pth', map_location='cpu'))

    X_num = np.load('data/X_num.npy')
    X_text = np.load('data/X_text.npy')
    current_prices = np.load('data/current_prices.npy')
    y_raw = np.load('data/y_raw.npy')
    scalers = load_scalers('models/scalers.joblib')

    results = backtest(model, X_num, X_text, current_prices, y_raw, target_scaler=scalers['target_scaler'])
    print(f"Final balance: ${results['final_balance']:.2f}")
    print(f"Buy-and-hold balance: ${results['buy_and_hold_balance']:.2f}")
    print(f"Trades executed: {results['trades']}")
    print(f"Direction accuracy: {results['direction_accuracy']:.2%}")
