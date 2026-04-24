import torch
import torch.nn as nn
from transformers import BertModel, BertTokenizer

class LateFusionModel(nn.Module):
    def __init__(self, num_features, hidden_size=64, num_layers=2):
        super(LateFusionModel, self).__init__()
        # Branch A: LSTM for numerical data
        self.lstm = nn.LSTM(num_features, hidden_size, num_layers, batch_first=True)
        self.lstm_fc = nn.Linear(hidden_size, 32)

        # Branch B: FinBERT for textual
        self.bert = BertModel.from_pretrained('ProsusAI/finbert')
        self.bert_fc = nn.Linear(768, 32)  # FinBERT hidden size

        # Fusion
        self.fusion_fc = nn.Linear(32 + 32, 1)  # Concat and predict price

    def forward(self, num_input, text_input):
        # Numerical branch
        lstm_out, _ = self.lstm(num_input)
        lstm_out = lstm_out[:, -1, :]  # Last hidden state
        num_out = torch.relu(self.lstm_fc(lstm_out))

        # Textual branch
        # For simplicity, assume text_input is sentiment encoded as float
        # But to use BERT, need to process headlines
        # For now, since we have sentiment, use it directly
        # But to make it proper, let's assume text_input is headlines
        # But for simplicity, use the sentiment as input
        text_out = torch.relu(self.bert_fc(text_input.unsqueeze(-1).float()))  # Dummy

        # Fusion
        fused = torch.cat((num_out, text_out), dim=1)
        output = self.fusion_fc(fused)
        return output

# For proper BERT, need tokenizer
tokenizer = BertTokenizer.from_pretrained('ProsusAI/finbert')

def encode_headlines(headlines):
    inputs = tokenizer(headlines, return_tensors='pt', padding=True, truncation=True, max_length=128)
    return inputs

# But for simplicity, since we have sentiment, use that.

# Updated model to use sentiment directly
class SimpleLateFusionModel(nn.Module):
    def __init__(self, num_features, hidden_size=64, num_layers=2):
        super(SimpleLateFusionModel, self).__init__()
        self.lstm = nn.LSTM(num_features, hidden_size, num_layers, batch_first=True)
        self.lstm_fc = nn.Linear(hidden_size, 32)
        self.text_fc = nn.Linear(1, 32)  # Sentiment as input
        self.fusion_fc = nn.Linear(64, 1)

    def forward(self, num_input, sentiment):
        lstm_out, _ = self.lstm(num_input)
        lstm_out = lstm_out[:, -1, :]
        num_out = torch.relu(self.lstm_fc(lstm_out))
        text_out = torch.relu(self.text_fc(sentiment.unsqueeze(-1).float()))
        fused = torch.cat((num_out, text_out), dim=1)
        output = self.fusion_fc(fused)
        return output