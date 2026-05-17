import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import pandas as pd
import random
from sklearn.model_selection import train_test_split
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

csv_path = r"E:\AB\ai_ml_apps_lab_github_2026\4Transformer\daily-min-temperatures.csv"
INPUT_WINDOW = 100
OUTPUT_WINDOW = 5
BATCH_SIZE = 16
EPOCHS = 2
FEATURE_SIZE = 250
future_steps = 1000
lr = 0.0001

# csv_path = r"E:\AB\ai_ml_apps_lab_github_2026\4Transformer\airline-passengers.csv"
# INPUT_WINDOW = 10
# OUTPUT_WINDOW = 2
# BATCH_SIZE = 8
# EPOCHS = 5
# FEATURE_SIZE = 250
# future_steps = 10
# lr = 0.0001

# if date is used as encoding, we will add month, day and weekday as features (total 4 features)
# if data is not provided to the model, it will not learn any positional information, so we need to add some encoding

# =========================================================
# LOAD DATA
# =========================================================


target_scaler = MinMaxScaler(feature_range=(-1, 1))

# csv_path = r"E:\AB\ai_ml_apps_lab_github_2026\4Transformer\daily-min-temperatures.csv"

df = pd.read_csv(csv_path)

# convert date column
df['Date'] = pd.to_datetime(df['Date'])

# signal
signal = df['Temp'].values.reshape(-1, 1)


df['month'] = df['Date'].dt.month
df['day'] = df['Date'].dt.day
df['weekday'] = df['Date'].dt.weekday

features = df[
    ['Temp', 'month', 'day', 'weekday']
].values

# scale
features_scaled = target_scaler.fit_transform(features)


X = []
y = []

for i in range(
    len(features_scaled)
    - INPUT_WINDOW
    - OUTPUT_WINDOW
):

    seq_x = features_scaled[
        i : i + INPUT_WINDOW
    ]

    seq_y = features_scaled[
        i + INPUT_WINDOW :
        i + INPUT_WINDOW + OUTPUT_WINDOW,
        0:1
    ]

    X.append(seq_x)
    y.append(seq_y)

X = np.array(X, dtype=np.float32)
y = np.array(y, dtype=np.float32)

print("X shape:", X.shape)
print("y shape:", y.shape)


# =========================================================
# INPUT SIZE
# =========================================================

INPUT_FEATURES = X.shape[2]


# =========================================================
# TRANSFORMER MODEL
# =========================================================

class TransformerModel(nn.Module):

    def __init__(self):

        super().__init__()

        self.input_layer = nn.Linear(
            INPUT_FEATURES,
            FEATURE_SIZE
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=FEATURE_SIZE,
            nhead=10,
            batch_first=True
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=2
        )

        self.output_layer = nn.Linear(
            FEATURE_SIZE,
            1
        )

    def forward(self, x):

        x = self.input_layer(x)

        # causal mask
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
# TRAIN / TEST SPLIT
# =========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    shuffle=False
)

# =========================================================
# DATA LOADER
# =========================================================

train_dataset = TensorDataset(
    torch.tensor(X_train, dtype=torch.float32),
    torch.tensor(y_train, dtype=torch.float32)
)

test_dataset = TensorDataset(
    torch.tensor(X_test, dtype=torch.float32),
    torch.tensor(y_test, dtype=torch.float32)
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=1,
    shuffle=False
)
# =========================================================
# MODEL
# =========================================================

model = TransformerModel().to(device)

criterion = nn.MSELoss()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=lr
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

    for X_batch, y_batch in test_loader:

        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        output = model(X_batch)

        pred = output[:, -1, 0]

        true = y_batch[:, -1, 0]

        test_predictions.extend(
            pred.cpu().numpy()
        )

        test_real.extend(
            true.cpu().numpy()
        )

test_predictions = np.array(
    test_predictions
).reshape(-1, 1)

test_real = np.array(
    test_real
).reshape(-1, 1)

# =========================================================
# SIMPLE INVERSE TRANSFORM
# =========================================================

test_predictions_inv = target_scaler.inverse_transform(
    np.concatenate(
        [
            test_predictions,
            np.zeros((len(test_predictions), 3))
        ],
        axis=1
    )
)[:, 0]

test_real_inv = target_scaler.inverse_transform(
    np.concatenate(
        [
            test_real,
            np.zeros((len(test_real), 3))
        ],
        axis=1
    ),
)[:, 0]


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



       
    # for _ in range(future_steps):

    #     output = model(current_seq)

    #     next_value = output[0, -1, 0].item()

    #     predictions.append(next_value)


    #     last_features = current_seq[:, -1, :].clone()

    #     next_input = last_features.unsqueeze(1)

    #     next_input[:, 0, 0] = next_value

            
    #     current_seq = torch.cat(
    #         [
    #             current_seq[:, 1:, :],
    #             next_input
    #         ],
    #         dim=1
    #     )
# =========================================================
# FUTURE DATE FEATURES
# =========================================================

last_date = df['Date'].iloc[-1]

# ==========================================
# GET SCALER LIMITS ONCE
# ==========================================

temp_min, temp_max = target_scaler.data_min_[0], target_scaler.data_max_[0]

month_min, month_max = target_scaler.data_min_[1], target_scaler.data_max_[1]

day_min, day_max = target_scaler.data_min_[2], target_scaler.data_max_[2]

weekday_min, weekday_max = target_scaler.data_min_[3], target_scaler.data_max_[3]

# ==========================================
# HELPER FUNCTION
# ==========================================

def scale_feature(value, min_value, max_value):
    return (
        2 * (value - min_value)
        / (max_value - min_value)
    ) - 1

# ==========================================
# FUTURE PREDICTION LOOP
# ==========================================

for step in range(future_steps):

    # --------------------------------------
    # MODEL PREDICTION
    # --------------------------------------

    output = model(current_seq)

    next_value = output[0, -1, 0].item()

    predictions.append(next_value)

    # --------------------------------------
    # CREATE FUTURE DATE
    # --------------------------------------

    future_date = last_date + pd.Timedelta(days=step + 1)

    # --------------------------------------
    # EXTRACT DATE FEATURES
    # --------------------------------------

    month = future_date.month
    day = future_date.day
    weekday = future_date.weekday()

    # --------------------------------------
    # SCALE DATE FEATURES
    # --------------------------------------

    month_scaled = scale_feature(
        month,
        month_min,
        month_max
    )

    day_scaled = scale_feature(
        day,
        day_min,
        day_max
    )

    weekday_scaled = scale_feature(
        weekday,
        weekday_min,
        weekday_max
    )


    # =====================================
    # NEXT INPUT
    # =====================================

    next_input = torch.tensor(
        [[[
            next_value,
            month_scaled,
            day_scaled,
            weekday_scaled
        ]]],
        dtype=torch.float32
    ).to(device)

    current_seq = torch.cat(
        [
            current_seq[:, 1:, :],
            next_input
        ],
        dim=1
    )
      
predictions = target_scaler.inverse_transform(
    np.concatenate(
        [
            np.array(predictions).reshape(-1, 1),
            np.zeros((len(predictions), 3))
        ],
        axis=1
    )
)[:, 0]

# real_values = target_scaler.inverse_transform(
#     np.concatenate(
#         [
#             np.array(real_values).reshape(-1, 1),
#             np.zeros((len(real_values), 3))
#         ],
#         axis=1
#     )
# )[:, 0]
real_values = signal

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
















# import numpy as np
# import torch
# import torch.nn as nn
# import matplotlib.pyplot as plt
# import pandas as pd
# import random
# from sklearn.model_selection import train_test_split
# from sklearn.preprocessing import MinMaxScaler
# from torch.utils.data import DataLoader, TensorDataset


# # =========================================================
# # DEVICE
# # =========================================================

# device = torch.device(
#     "cuda" if torch.cuda.is_available() else "cpu"
# )


# seed = 0

# random.seed(seed)
# np.random.seed(seed)

# torch.manual_seed(seed)
# torch.cuda.manual_seed(seed)
# torch.cuda.manual_seed_all(seed)

# torch.backends.cudnn.deterministic = True
# torch.backends.cudnn.benchmark = False

# # =========================================================
# # PARAMETERS
# # =========================================================

# csv_path = r"E:\AB\ai_ml_apps_lab_github_2026\4Transformer\daily-min-temperatures.csv"
# INPUT_WINDOW = 100
# OUTPUT_WINDOW = 5
# BATCH_SIZE = 16
# EPOCHS = 2
# FEATURE_SIZE = 250
# future_steps = 1000
# lr = 0.0001

# # csv_path = r"E:\AB\ai_ml_apps_lab_github_2026\4Transformer\airline-passengers.csv"
# # INPUT_WINDOW = 10
# # OUTPUT_WINDOW = 2
# # BATCH_SIZE = 8
# # EPOCHS = 20
# # FEATURE_SIZE = 250
# # future_steps = 10
# # lr = 0.0001

# # if date is used as encoding, we will add month, day and weekday as features (total 4 features)
# # if data is not provided to the model, it will not learn any positional information, so we need to add some encoding

# # =========================================================
# # LOAD DATA
# # =========================================================


# df = pd.read_csv(csv_path)

# df['Date'] = pd.to_datetime(df['Date'])

# # target
# signal = df['Temp'].values.reshape(-1, 1)

# # =========================================================
# # DATE FEATURES
# # =========================================================

# # always available
# df['year'] = df['Date'].dt.year
# df['month'] = df['Date'].dt.month

# feature_columns = ['Temp', 'year', 'month']

# # only add day + weekday if day exists in dataset
# if df['Date'].dt.day.nunique() > 1:

#     df['day'] = df['Date'].dt.day
#     df['weekday'] = df['Date'].dt.weekday

#     feature_columns += ['day', 'weekday']

# features = df[feature_columns].values


# # =========================================================
# # SIMPLE SCALING
# # =========================================================

# # scale only target
# target_scaler = MinMaxScaler(feature_range=(-1, 1))

# features = target_scaler.fit_transform(
#     features
# )

# # # scale all extra features separately
# # for col in range(1, features.shape[1]):

# #     scaler = MinMaxScaler(feature_range=(-1, 1))

# #     features[:, col:col+1] = scaler.fit_transform(
# #         features[:, col:col+1]
# #     )

# features_scaled = features

# X = []
# y = []

# for i in range(
#     len(features_scaled)
#     - INPUT_WINDOW
#     - OUTPUT_WINDOW
# ):

#     seq_x = features_scaled[
#         i : i + INPUT_WINDOW
#     ]

#     seq_y = features_scaled[
#         i + INPUT_WINDOW :
#         i + INPUT_WINDOW + OUTPUT_WINDOW,
#         0:1
#     ]

#     X.append(seq_x)
#     y.append(seq_y)

# X = np.array(X, dtype=np.float32)
# y = np.array(y, dtype=np.float32)

# print("X shape:", X.shape)
# print("y shape:", y.shape)


# # =========================================================
# # INPUT SIZE
# # =========================================================

# INPUT_FEATURES = X.shape[2]


# # =========================================================
# # TRANSFORMER MODEL
# # =========================================================

# class TransformerModel(nn.Module):

#     def __init__(self):

#         super().__init__()

#         self.input_layer = nn.Linear(
#             INPUT_FEATURES,
#             FEATURE_SIZE
#         )

#         encoder_layer = nn.TransformerEncoderLayer(
#             d_model=FEATURE_SIZE,
#             nhead=10,
#             batch_first=True
#         )

#         self.transformer = nn.TransformerEncoder(
#             encoder_layer,
#             num_layers=2
#         )

#         self.output_layer = nn.Linear(
#             FEATURE_SIZE,
#             1
#         )

#     def forward(self, x):

#         x = self.input_layer(x)

#         # causal mask
#         seq_len = x.size(1)

#         mask = torch.triu(
#             torch.ones(
#                 seq_len,
#                 seq_len,
#                 device=x.device
#             ) * float('-inf'),
#             diagonal=1
#         )

#         x = self.transformer(
#             x,
#             mask=mask
#         )

#         x = self.output_layer(x)

#         return x
    


# # =========================================================
# # TRAIN / TEST SPLIT
# # =========================================================

# X_train, X_test, y_train, y_test = train_test_split(
#     X,
#     y,
#     test_size=0.2,
#     shuffle=False
# )
# # =========================================================
# # DATA LOADER
# # =========================================================

# train_dataset = TensorDataset(
#     torch.tensor(X_train, dtype=torch.float32),
#     torch.tensor(y_train, dtype=torch.float32)
# )

# test_dataset = TensorDataset(
#     torch.tensor(X_test, dtype=torch.float32),
#     torch.tensor(y_test, dtype=torch.float32)
# )

# train_loader = DataLoader(
#     train_dataset,
#     batch_size=BATCH_SIZE,
#     shuffle=True
# )

# test_loader = DataLoader(
#     test_dataset,
#     batch_size=1,
#     shuffle=False
# )
# # =========================================================
# # MODEL
# # =========================================================

# model = TransformerModel().to(device)

# criterion = nn.MSELoss()

# optimizer = torch.optim.AdamW(
#     model.parameters(),
#     lr=lr
# )


# # =========================================================
# # TRAINING
# # =========================================================

# for epoch in range(EPOCHS):

#     model.train()

#     total_loss = 0

#     for X_batch, y_batch in train_loader:

#         X_batch = X_batch.to(device)
#         y_batch = y_batch.to(device)

#         optimizer.zero_grad()

#         output = model(X_batch)

#         # loss only on future points
#         loss = criterion(
#             output[:, -OUTPUT_WINDOW:, :],
#             y_batch[:, -OUTPUT_WINDOW:, :]
#         )

#         loss.backward()

#         optimizer.step()

#         total_loss += loss.item()

#     print(
#         f"Epoch {epoch+1:03d} | "
#         f"Loss: {total_loss/len(train_loader):.6f}"
#     )

# # =========================================================
# # TEST PREDICTION + ACCURACY
# # =========================================================

# model.eval()

# test_predictions = []
# test_real = []

# with torch.no_grad():

#     for X_batch, y_batch in test_loader:

#         X_batch = X_batch.to(device)
#         y_batch = y_batch.to(device)

#         output = model(X_batch)

#         pred = output[:, -1, 0]

#         true = y_batch[:, -1, 0]

#         test_predictions.extend(
#             pred.cpu().numpy()
#         )

#         test_real.extend(
#             true.cpu().numpy()
#         )

# test_predictions = np.array(
#     test_predictions
# ).reshape(-1, 1)

# test_real = np.array(
#     test_real
# ).reshape(-1, 1)

# # =========================================================
# # SIMPLE INVERSE TRANSFORM
# # =========================================================

# test_predictions_inv = target_scaler.inverse_transform(
#     np.concatenate(
#         [
#             test_predictions,
#             np.zeros((len(test_predictions), 3))
#         ],
#         axis=1
#     )
# )[:, 0]

# test_real_inv = target_scaler.inverse_transform(
#     np.concatenate(
#         [
#             test_real,
#             np.zeros((len(test_real), 3))
#         ],
#         axis=1
#     ),
# )[:, 0]

# # =========================================================
# # ACCURACY METRICS
# # =========================================================

# from sklearn.metrics import (
#     mean_squared_error,
#     mean_absolute_error,
#     r2_score
# )

# mse = mean_squared_error(
#     test_real_inv,
#     test_predictions_inv
# )

# rmse = np.sqrt(mse)

# mae = mean_absolute_error(
#     test_real_inv,
#     test_predictions_inv
# )

# r2 = r2_score(
#     test_real_inv,
#     test_predictions_inv
# )

# print("\nTEST RESULTS")
# print(f"MSE  : {mse:.6f}")
# print(f"RMSE : {rmse:.6f}")
# print(f"MAE  : {mae:.6f}")
# print(f"R2   : {r2:.6f}")

# # =========================================================
# # PREDICT + FUTURE FORECAST + PLOT
# # =========================================================


# model.eval()

# predictions = []
# real_values = []

# with torch.no_grad():

#     # =========================================
#     # Predict over real data
#     # =========================================

#     for i in range(len(X)):

#         seq = torch.tensor(
#             X[i],
#             dtype=torch.float32
#         ).unsqueeze(0).to(device)

#         output = model(seq)

#         pred = output[0, -1, 0].item()

#         true = y[i, -1, 0]

#         predictions.append(pred)
#         real_values.append(true)


#     # =========================================
#     # Future Forecast
#     # =========================================

#     current_seq = torch.tensor(
#         X[-1],
#         dtype=torch.float32
#     ).unsqueeze(0).to(device)



       
#     # for _ in range(future_steps):

#     #     output = model(current_seq)

#     #     next_value = output[0, -1, 0].item()

#     #     predictions.append(next_value)


#     #     last_features = current_seq[:, -1, :].clone()

#     #     next_input = last_features.unsqueeze(1)

#     #     next_input[:, 0, 0] = next_value

            
#     #     current_seq = torch.cat(
#     #         [
#     #             current_seq[:, 1:, :],
#     #             next_input
#     #         ],
#     #         dim=1
#     #     )
# # =========================================================
# # FUTURE DATE FEATURES
# # =========================================================

# last_date = df['Date'].iloc[-1]

# # ==========================================
# # GET SCALER LIMITS ONCE
# # ==========================================

# # temp_min, temp_max = scaler.data_min_[0], scaler.data_max_[0]

# # month_min, month_max = scaler.data_min_[1], scaler.data_max_[1]

# # day_min, day_max = scaler.data_min_[2], scaler.data_max_[2]

# # weekday_min, weekday_max = scaler.data_min_[3], scaler.data_max_[3]

# # ==========================================
# # HELPER FUNCTION
# # ==========================================

# # def scale_feature(value, min_value, max_value):
# #     return (
# #         2 * (value - min_value)
# #         / (max_value - min_value)
# #     ) - 1
# # ==========================================
# # FUTURE PREDICTION LOOP
# # ==========================================

# for step in range(future_steps):

#     output = model(current_seq)

#     next_value = output[0, -1, 0].item()

#     predictions.append(next_value)

#     if 'day' in feature_columns:
#             future_date = last_date + pd.Timedelta(days=step + 1)

#     else:
#         future_date = last_date + pd.DateOffset(months=step + 1)

#     # -----------------------------
#     # create next feature vector
#     # -----------------------------

#     next_features = [next_value]

#     # year
#     year_scaled = (
#         2 * (
#             future_date.year - df['year'].min()
#         )
#         / (
#             df['year'].max() - df['year'].min()
#         )
#     ) - 1

#     next_features.append(year_scaled)

#     # month
#     month_scaled = (
#         2 * (
#             future_date.month - 1
#         )
#         / (
#             12 - 1
#         )
#     ) - 1

#     next_features.append(month_scaled)

#     # only if day exists
#     if 'day' in feature_columns:

#         day_scaled = (
#             2 * (
#                 future_date.day - 1
#             )
#             / (
#                 31 - 1
#             )
#         ) - 1

#         weekday_scaled = (
#             2 * (
#                 future_date.weekday() - 0
#             )
#             / (
#                 6 - 0
#             )
#         ) - 1

#         next_features.append(day_scaled)
#         next_features.append(weekday_scaled)

#     next_input = torch.tensor(
#         [[next_features]],
#         dtype=torch.float32
#     ).to(device)

#     current_seq = torch.cat(
#         [
#             current_seq[:, 1:, :],
#             next_input
#         ],
#         dim=1
#     )

# # =========================================================
# # SIMPLE INVERSE TRANSFORM
# # =========================================================
# predictions = target_scaler.inverse_transform(
#     np.concatenate(
#         [
#             np.array(predictions).reshape(-1, 1),
#             np.zeros((len(predictions), 3))
#         ],
#         axis=1
#     )
# )[:, 0]

# real_values = target_scaler.inverse_transform(
#     np.concatenate(
#         [
#             np.array(real_values).reshape(-1, 1),
#             np.zeros((len(real_values), 3))
#         ],
#         axis=1
#     )
# )[:, 0]

# # =========================================================
# # PLOT
# # =========================================================

# plt.figure(figsize=(15, 5))

# # real
# plt.plot(
#     real_values,
#     color="blue",
#     label="Real"
# )

# # predicted + future
# plt.plot(
#     predictions,
#     color="red",
#     label="Predicted"
# )

# plt.legend()

# plt.grid(True)

# plt.show()