import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from src.model import SimpleLateFusionModel
from src.preprocessing import preprocess_data

def train_model(X_num, y, X_text, epochs=100, batch_size=32, model_path='models/model.pth'):
    X_num = torch.tensor(X_num, dtype=torch.float32)
    y = torch.tensor(y, dtype=torch.float32)
    X_text = torch.tensor(X_text, dtype=torch.float32)

    dataset = TensorDataset(X_num, X_text, y)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = SimpleLateFusionModel(num_features=X_num.shape[2])
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for num_batch, text_batch, y_batch in dataloader:
            optimizer.zero_grad()
            outputs = model(num_batch, text_batch)
            loss = criterion(outputs.squeeze(), y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        average_loss = total_loss / len(dataloader)
        print(f'Epoch {epoch+1}/{epochs}, Loss: {average_loss:.4f}')

    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    torch.save(model.state_dict(), model_path)
    return model


def train_from_raw(stock_path='data/stock_data.csv', news_path='data/news_data.csv', max_items=None):
    X_num, y, X_text, current_prices, y_raw, _, _ = preprocess_data(
        stock_path,
        news_path,
        max_items=max_items,
    )

    os.makedirs('data', exist_ok=True)
    np.save('data/X_num.npy', X_num)
    np.save('data/y.npy', y)
    np.save('data/X_text.npy', X_text)
    np.save('data/current_prices.npy', current_prices)
    np.save('data/y_raw.npy', y_raw)

    return train_model(X_num, y, X_text)


if __name__ == "__main__":
    model = train_from_raw()
