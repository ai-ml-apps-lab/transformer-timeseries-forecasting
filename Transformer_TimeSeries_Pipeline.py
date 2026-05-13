import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import pandas as pd
import random

from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, TensorDataset


# =========================================================
# DEVICE
# =========================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


seed = 0

random.seed(seed)
np.random.seed(seed)

torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.cuda.manual_seed_all(seed)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# =========================================================
# PARAMETERS
# =========================================================

INPUT_WINDOW = 100
OUTPUT_WINDOW = 5

BATCH_SIZE = 8
EPOCHS = 10

FEATURE_SIZE = 250

future_steps = 200

split = 2800

# =========================================================
# SYNTHETIC DATA
# =========================================================

time = np.arange(0, 400, 0.1)

# signal = (
#     np.sin(time)
#     + np.sin(time * 0.05)
#     + np.sin(time * 0.12)
#     * np.random.normal(-0.2, 0.2, len(time))
# )

# scale data
scaler = MinMaxScaler(feature_range=(-1, 1))

csv_path = r"E:\AB\ai_ml_apps_lab_github_2026\4Transformer\daily-min-temperatures.csv"
df = pd.read_csv(csv_path)
signal = df['Temp'].values

signal_scaled = scaler.fit_transform(
    signal.reshape(-1, 1)
)


# =========================================================
# CREATE SEQUENCES
# =========================================================

X = []
y = []

for i in range(
    len(signal_scaled)
    - INPUT_WINDOW
    - OUTPUT_WINDOW
):

    # past only
    seq_x = signal_scaled[
        i : i + INPUT_WINDOW
    ]

    # true future
    seq_y = signal_scaled[
        i + INPUT_WINDOW :
        i + INPUT_WINDOW + OUTPUT_WINDOW
    ]

    X.append(seq_x)
    y.append(seq_y)

X = np.array(X, dtype=np.float32)
y = np.array(y, dtype=np.float32)
print("X shape:", X.shape)
print("y shape:", y.shape)

# =========================================================
# TRAIN / TEST SPLIT
# =========================================================


X_train = X[:split]
y_train = y[:split]

X_test = X[split:]
y_test = y[split:]


# =========================================================
# DATA LOADER
# =========================================================

train_dataset = TensorDataset(
    torch.tensor(X_train, dtype=torch.float32),
    torch.tensor(y_train, dtype=torch.float32)
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)


# =========================================================
# POSITIONAL ENCODING
# =========================================================

class PositionalEncoding(nn.Module):

    def __init__(self, d_model, max_len=5000):

        super().__init__()

        pe = torch.zeros(max_len, d_model)

        position = torch.arange(
            0,
            max_len
        ).unsqueeze(1).float()

        div_term = torch.exp(
            torch.arange(0, d_model, 2).float()
            * (-np.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(
            position * div_term
        )

        pe[:, 1::2] = torch.cos(
            position * div_term
        )

        pe = pe.unsqueeze(0)

        self.register_buffer("pe", pe)

    def forward(self, x):

        return x + self.pe[:, :x.size(1)]


# =========================================================
# TRANSFORMER MODEL
# =========================================================

class TransformerModel(nn.Module):

    def __init__(self):

        super().__init__()

        self.input_layer = nn.Linear(
            1,
            FEATURE_SIZE
        )

        self.pos_encoder = PositionalEncoding(
            FEATURE_SIZE
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=FEATURE_SIZE,
            nhead=10,
            batch_first=True
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=1
        )

        self.output_layer = nn.Linear(
            FEATURE_SIZE,
            1
        )

    def forward(self, x):

        x = self.input_layer(x)

        x = self.pos_encoder(x)

        # x = self.transformer(x)

        seq_len = x.size(1)

        mask = torch.triu(
            torch.ones(
                seq_len,
                seq_len,
                device=x.device
            ) * float('-inf'),
            diagonal=1
        )

        x = self.transformer(
            x,
            mask=mask
        )

        x = self.output_layer(x)

        return x


# =========================================================
# MODEL
# =========================================================

model = TransformerModel().to(device)

criterion = nn.MSELoss()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=0.005
)


# =========================================================
# TRAINING
# =========================================================

for epoch in range(EPOCHS):

    model.train()

    total_loss = 0

    for X_batch, y_batch in train_loader:

        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()

        output = model(X_batch)

        # loss only on future points
        loss = criterion(
            output[:, -OUTPUT_WINDOW:, :],
            y_batch[:, -OUTPUT_WINDOW:, :]
        )

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    print(
        f"Epoch {epoch+1:03d} | "
        f"Loss: {total_loss/len(train_loader):.6f}"
    )


# =========================================================
# TEST PREDICTION + ACCURACY
# =========================================================

model.eval()

test_predictions = []
test_real = []

with torch.no_grad():

    for i in range(len(X_test)):

        seq = torch.tensor(
            X_test[i],
            dtype=torch.float32
        ).unsqueeze(0).to(device)

        output = model(seq)

        # last future prediction
        pred = output[0, -1, 0].item()

        # true last future value
        true = y_test[i, -1, 0]

        test_predictions.append(pred)
        test_real.append(true)

# convert to numpy
test_predictions = np.array(test_predictions).reshape(-1, 1)
test_real = np.array(test_real).reshape(-1, 1)

# inverse scaling
test_predictions_inv = scaler.inverse_transform(
    test_predictions
)

test_real_inv = scaler.inverse_transform(
    test_real
)

# =========================================================
# ACCURACY METRICS
# =========================================================

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

mse = mean_squared_error(
    test_real_inv,
    test_predictions_inv
)

rmse = np.sqrt(mse)

mae = mean_absolute_error(
    test_real_inv,
    test_predictions_inv
)

r2 = r2_score(
    test_real_inv,
    test_predictions_inv
)

print("\nTEST RESULTS")
print(f"MSE  : {mse:.6f}")
print(f"RMSE : {rmse:.6f}")
print(f"MAE  : {mae:.6f}")
print(f"R2   : {r2:.6f}")

# =========================================================
# PREDICT + FUTURE FORECAST + PLOT
# =========================================================

future_steps = 200

model.eval()

predictions = []
real_values = []

with torch.no_grad():

    # =========================================
    # Predict over real data
    # =========================================

    for i in range(len(X)):

        seq = torch.tensor(
            X[i],
            dtype=torch.float32
        ).unsqueeze(0).to(device)

        output = model(seq)

        pred = output[0, -1, 0].item()

        true = y[i, -1, 0]

        predictions.append(pred)
        real_values.append(true)

    # =========================================
    # Future Forecast
    # =========================================

    current_seq = torch.tensor(
        X[-1],
        dtype=torch.float32
    ).unsqueeze(0).to(device)

    for _ in range(future_steps):

        output = model(current_seq)

        next_value = output[0, -1, 0].item()

        predictions.append(next_value)

        next_input = torch.tensor(
            [[[next_value]]],
            dtype=torch.float32
        ).to(device)

        current_seq = torch.cat(
            [
                current_seq[:, 1:, :],
                next_input
            ],
            dim=1
        )

# inverse scale
predictions = scaler.inverse_transform(
    np.array(predictions).reshape(-1, 1)
).flatten()

real_values = scaler.inverse_transform(
    np.array(real_values).reshape(-1, 1)
).flatten()


# =========================================================
# PLOT
# =========================================================

plt.figure(figsize=(15, 5))

# real
plt.plot(
    real_values,
    color="blue",
    label="Real"
)

# predicted + future
plt.plot(
    predictions,
    color="red",
    label="Predicted"
)

plt.legend()

plt.grid(True)

plt.show()