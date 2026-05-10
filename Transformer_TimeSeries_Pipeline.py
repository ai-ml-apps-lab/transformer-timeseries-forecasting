import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import Dataset
from torch.utils.data import DataLoader

from sklearn.preprocessing import MinMaxScaler

import matplotlib.pyplot as plt

# =========================================================
# Device
# =========================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

torch.manual_seed(0)
np.random.seed(0)

# =========================================================
# Parameters
# =========================================================

SEQ_LEN = 100
PRED_LEN = 5

BATCH_SIZE = 8
EPOCHS = 5
LR = 1e-3

# =========================================================
# 1. Load Data
# =========================================================

def load_data(csv_path):

    df = pd.read_csv(csv_path)

    # convert timestamp column
    df["Date"] = pd.to_datetime(df["Date"])

    # keep target only
    values = df["Temp"].values.reshape(-1, 1)

    # scale
    scaler = MinMaxScaler()

    values_scaled = scaler.fit_transform(values)

    return df, values_scaled, scaler

# =========================================================
# 2. Create Sequences
# =========================================================

def create_sequences(data, seq_len):

    X = []
    y = []

    for i in range(len(data) - seq_len):

        X.append(
            data[i:i+seq_len]
        )

        y.append(
            data[i+seq_len]
        )

    X = np.array(X)
    y = np.array(y)

    return X, y

# =========================================================
# 3. Dataset
# =========================================================

class TimeSeriesDataset(Dataset):

    def __init__(self, X, y):

        self.X = torch.tensor(
            X,
            dtype=torch.float32
        )

        self.y = torch.tensor(
            y,
            dtype=torch.float32
        )

    def __len__(self):

        return len(self.X)

    def __getitem__(self, idx):

        return self.X[idx], self.y[idx]

# =========================================================
# 4. Positional Encoding
# =========================================================

class PositionalEncoding(nn.Module):

    def __init__(self, d_model, max_len=5000):

        super().__init__()

        pe = torch.zeros(max_len, d_model)

        position = torch.arange(
            0,
            max_len
        ).unsqueeze(1)

        div_term = torch.exp(
            torch.arange(0, d_model, 2)
            * (-np.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)

        self.register_buffer("pe", pe)

    def forward(self, x):

        return x + self.pe[:, :x.size(1)]

# =========================================================
# 5. Transformer Model
# =========================================================

class TransformerModel(nn.Module):

    def __init__(
        self,
        d_model=240,
        nhead=4,
        num_layers=1,
        dropout=0.1
    ):

        super().__init__()

        self.input_layer = nn.Linear(1, d_model)

        self.pos_encoder = PositionalEncoding(d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dropout=dropout,
            batch_first=True
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        self.fc_out = nn.Linear(d_model, 10)

    def forward(self, x):

        x = self.input_layer(x)

        x = self.pos_encoder(x)

        x = self.transformer(x)

        x = x[:, -1, :]

        x = self.fc_out(x)

        return x

# =========================================================
# 6. Train Function
# =========================================================

def train_model(model, dataloader):

    criterion = nn.MSELoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR
    )

    model.train()

    for epoch in range(EPOCHS):

        total_loss = 0

        for X_batch, y_batch in dataloader:

            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()

            output = model(X_batch)

            loss = criterion(output, y_batch)

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                1.0
            )

            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(dataloader)

        print(
            f"Epoch {epoch+1:03d} | "
            f"Loss: {avg_loss:.6f}"
        )

# =========================================================
# 7. Prediction Function
# =========================================================

def predict(
    model,
    data_scaled,
    scaler,
    seq_len,
    pred_len
):

    model.eval()

    predictions = []

    # =====================================================
    # Predict all available points
    # =====================================================

    with torch.no_grad():

        for i in range(len(data_scaled) - seq_len):

            seq = data_scaled[
                i:i+seq_len
            ]

            seq = torch.tensor(
                seq,
                dtype=torch.float32
            ).unsqueeze(0).to(device)

            pred = model(seq)

            predictions.append(
                pred.cpu().numpy().flatten()[0]
            )

    predictions = np.array(predictions)

    # inverse transform
    predictions_inverse = scaler.inverse_transform(
        predictions.reshape(-1, 1)
    ).flatten()

    # =====================================================
    # Future Forecast
    # =====================================================

    future_predictions = []

    last_seq = data_scaled[-seq_len:]

    current_seq = torch.tensor(
        last_seq,
        dtype=torch.float32
    ).unsqueeze(0).to(device)

    with torch.no_grad():

        for _ in range(pred_len):

            pred = model(current_seq)

            next_value = pred.item()

            future_predictions.append(next_value)

            next_input = current_seq.clone()

            next_input[:, :-1, :] = current_seq[:, 1:, :]

            next_input[:, -1, :] = next_value

            current_seq = next_input

    future_predictions = np.array(
        future_predictions
    )

    future_inverse = scaler.inverse_transform(
        future_predictions.reshape(-1, 1)
    ).flatten()

    return predictions_inverse, future_inverse

# =========================================================
# 8. Plot Function
# =========================================================

def plot_results(
    df,
    predictions,
    future_predictions,
    seq_len
):

    real = df["Temp"].values

    plt.figure(figsize=(15, 6))

    # actual
    plt.plot(
        real,
        color="blue",
        label="Actual"
    )

    # predicted
    pred_x = np.arange(
        seq_len,
        seq_len + len(predictions)
    )

    plt.plot(
        pred_x,
        predictions,
        color="red",
        linewidth=2,
        label="Predicted"
    )
    future_x = np.arange(
        len(real),
        len(real) + len(future_predictions)
    )

    plt.plot(
        future_x,
        future_predictions,
        color="green",
        linewidth=3,
        label="Future Forecast"
    )
    plt.axvline(
        x=len(real)-1,
        linestyle=":",
        color="black"
    )

    plt.title(
        "Transformer Time-Series Forecast"
    )

    plt.xlabel("Time")

    plt.ylabel("Temp")

    plt.legend()

    plt.grid(True)

    plt.show()

# =========================================================
# 9. Main
# =========================================================

# example:
# Date,Temp
# 1981-01-01,20.7

csv_path = r"C:/Users/Lenovo/Downloads/daily-min-temperatures.csv"

df, data_scaled, scaler = load_data(csv_path)

X, y = create_sequences(
    data_scaled,
    SEQ_LEN
)

dataset = TimeSeriesDataset(X, y)

dataloader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

model = TransformerModel().to(device)

train_model(
    model,
    dataloader
)

predictions, future_predictions = predict(
    model,
    data_scaled,
    scaler,
    SEQ_LEN,
    PRED_LEN
)

plot_results(
    df,
    predictions,
    future_predictions,
    SEQ_LEN
)