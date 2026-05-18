# Transformer recursive autoregressive time series forecasting pipeline (predict only 1-step ahead)
'''OOP'''


import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import pandas as pd
import random
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)


# LOAD DATA
def date_features(csv_path):

    df = pd.read_csv(csv_path)
    df = df.dropna().reset_index(drop=True)

    df['Date'] = pd.to_datetime(df['Date'])

    # target
    signal = df['Temp'].values.reshape(-1, 1)

    # DATE FEATURES
    # always available
    df['year'] = df['Date'].dt.year
    df['month'] = df['Date'].dt.month
    # df['month'] = np.sin(2*np.pi*df['Date'].dt.month/12)

    feature_columns = ['Temp', 'year', 'month']

    # only add day + weekday if day exists in dataset
    if df['Date'].dt.day.nunique() > 1:

        df['day'] = df['Date'].dt.day
        df['weekday'] = df['Date'].dt.weekday

        feature_columns += ['day', 'weekday']

    features = df[feature_columns].values

    # SIMPLE SCALING
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)

    return features_scaled, signal, df, features, scaler, feature_columns

def sequence_data(features_scaled, INPUT_WINDOW):
    X = []
    y = []

    for i in range(
        len(features_scaled)
        - INPUT_WINDOW
        - 1
    ):

        seq_x = features_scaled[
            i : i + INPUT_WINDOW
        ]

        seq_y = features_scaled[
            i + INPUT_WINDOW :
            i + INPUT_WINDOW + 1,
            0:1
        ]

        X.append(seq_x)
        y.append(seq_y)

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.float32)

    print("X shape:", X.shape)
    print("y shape:", y.shape)

    # INPUT SIZE
    INPUT_FEATURES = X.shape[2]

    return X, y, INPUT_FEATURES


# TRANSFORMER MODEL
class TransformerModel(nn.Module):

    def __init__(self, INPUT_FEATURES=3, FEATURE_SIZE=128, nhead=8, num_layers=4):

        super().__init__()

        self.input_layer = nn.Linear(
            INPUT_FEATURES,
            FEATURE_SIZE
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=FEATURE_SIZE, #embedding dimension
            nhead=nhead, #number of attention heads
            batch_first=True #(batch, seq_len, features)
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer, #stacking multiple layers
            num_layers=num_layers 
        )

        self.output_layer = nn.Linear(
            FEATURE_SIZE,
            1
        )

    def forward(self, x):

        # (batch, seq_len, features) -> (batch, 1)

        x = self.input_layer(x)

        # causal mask to prevent attention to future tokens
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

        # only last timestep
        x = x[:, -1, :]

        x = self.output_layer(x)

        return x


# TRAIN / TEST SPLIT
def train_test_dataset(X, y, test_size=0.2, BATCH_SIZE=16, shuffle=False):

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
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
        batch_size=BATCH_SIZE,
        shuffle=False
    )
    return train_loader, test_loader


# TRAINING
def train_model(model, train_loader, EPOCHS, lr, weight_decay):

    criterion = nn.MSELoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay
    )

    for epoch in range(EPOCHS):

        model.train()

        total_loss = 0

        for X_batch, y_batch in train_loader:

            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()

            output = model(X_batch)


            target = y_batch[:, -1, :] #(batch_size, 1)
            loss = criterion(
                output,
                target
            )

            loss.backward()

            optimizer.step()

            total_loss += loss.item()

        print(
            f"Epoch {epoch+1:03d} | "
            f"Loss: {total_loss/len(train_loader):.6f}"
        )
    return model


# TEST PREDICTION + ACCURACY
def test_model(model, test_loader, scaler, features_scaled):

    model.eval()

    test_predictions = []
    test_real = []

    with torch.no_grad():

        for X_batch, y_batch in test_loader:

            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            output = model(X_batch)

            pred = output[:, 0] #(batch_size, )

            true = y_batch[:, -1, 0] #(batch_size, )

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


    test_predictions_inv = scaler.inverse_transform(
        np.concatenate(
            [test_predictions, np.zeros((test_predictions.shape[0], features_scaled.shape[1] - 1))],
            axis=1
        )
    )[:, 0]

    test_real_inv = scaler.inverse_transform(
        np.concatenate(
            [test_real, np.zeros((test_real.shape[0], features_scaled.shape[1] - 1))],
            axis=1
        )
    )[:, 0]


    # ACCURACY METRICS
    mae = mean_absolute_error(
        test_real_inv,
        test_predictions_inv
    )

    r2 = r2_score(
        test_real_inv,
        test_predictions_inv
    )

    print("\nTEST RESULTS")
    print(f"MAE  : {mae:.6f}")
    print(f"R2   : {r2:.6f}")

    return test_predictions_inv, test_real_inv

# SCALE FUNCTION
def scale_feature(value, mean_value, std_value):
    return (value - mean_value) / std_value if std_value != 0 else 0

# PREDICT + FUTURE FORECAST + PLOT
def predict_future(model, X, features_scaled, scaler, df, feature_columns, features, future_steps):

    model.eval()

    predictions = []

    with torch.no_grad():

        # Predict over real data
        for i in range(len(X)):

            seq = torch.tensor(
                X[i],
                dtype=torch.float32
            ).unsqueeze(0).to(device)

            output = model(seq)

            pred = output[0, 0].item() 

            predictions.append(pred)


        # Future Forecast
        current_seq = torch.tensor(
            X[-1],
            dtype=torch.float32
        ).unsqueeze(0).to(device)



    # FUTURE DATE FEATURES
    last_date = df['Date'].iloc[-1]


    # GET SCALER LIMITS ONCE
    mean_vals = np.mean(features, axis=0)
    std_vals = np.std(features, axis=0)

    temp_mean, temp_std = mean_vals[0], std_vals[0]
    year_mean, year_std = mean_vals[1], std_vals[1]
    month_mean, month_std = mean_vals[2], std_vals[2]
    if 'day' in feature_columns:
        day_mean, day_std = mean_vals[3], std_vals[3]
        weekday_mean, weekday_std = mean_vals[4], std_vals[4]



    # FUTURE PREDICTION LOOP
    for step in range(future_steps):

        output = model(current_seq)

        next_value = output[0, 0].item()

        predictions.append(next_value)

        if 'day' in feature_columns:
            future_date = last_date + pd.Timedelta(days=step + 1)

        else:
            future_date = last_date + pd.DateOffset(months=step + 1)

        # create next feature vector
        year = future_date.year
        month = future_date.month
        if 'day' in feature_columns:
            day = future_date.day
            weekday = future_date.weekday()

        next_features = []

        # year = future_date.year
        # month = future_date.month
        # feats = [next_value, year, month]
        # if 'day' in feature_columns:
        #     day = future_date.day
        #     weekday = future_date.weekday()
        #     feats += [day, weekday]
        
        # scaled = scaler.transform(np.array([feats]))[0]
        # next_features = scaled.tolist()


        year_scaled = scale_feature(year, year_mean, year_std)
        month_scaled = scale_feature(month, month_mean, month_std)
        next_features = [next_value, year_scaled, month_scaled]

        if 'day' in feature_columns:
            day_scaled = scale_feature(day, day_mean, day_std)
            weekday_scaled = scale_feature(weekday, weekday_mean, weekday_std)
            next_features += [day_scaled, weekday_scaled]

        next_input = torch.tensor(
            [[next_features]],  
            dtype=torch.float32
        ).to(device)

        current_seq = torch.cat(
            [
                current_seq[:, 1:, :],
                next_input
            ],
            dim=1
        )


    real_values = signal

    predictions = scaler.inverse_transform(
        np.concatenate(
            [np.array(predictions).reshape(-1, 1), np.zeros((len(predictions), features_scaled.shape[1] - 1))],
            axis=1
        )
    )[:, 0] 

    return predictions, real_values


# PLOT
def plot_results(predictions, real_values, INPUT_WINDOW, future_steps):
        
    plt.figure(figsize=(15, 5))

    # ---------------------------------
    # REAL SIGNAL
    # ---------------------------------

    plt.plot(
        real_values,
        color="blue",
        label="Real"
    )

    # ---------------------------------
    # HISTORICAL PREDICTIONS
    # ---------------------------------

    hist_preds = predictions[:-future_steps]

    pred_plot = np.full(
        len(real_values),
        np.nan
    )

    pred_plot[
        INPUT_WINDOW:
        INPUT_WINDOW + len(hist_preds)
    ] = hist_preds

    plt.plot(
        pred_plot,
        color="red",
        label="Predicted"
    )

    # ---------------------------------
    # FUTURE FORECAST
    # ---------------------------------

    future_preds = predictions[-future_steps:]

    future_x = np.arange(
        INPUT_WINDOW + len(hist_preds) - 1,
        INPUT_WINDOW + len(hist_preds) - 1 + future_steps
    )

    plt.plot(
        future_x,
        future_preds,
        color="green",
        label="Future Forecast"
    )

    plt.legend()

    plt.grid(True)

    plt.show()


if __name__ == "__main__":

        
    # DEVICE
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

    # csv_path = r"E:\AB\ai_ml_apps_lab_github_2026\4Transformer\seasonality_csv_data\daily-min-temperatures.csv"
    # INPUT_WINDOW = 100
    # BATCH_SIZE = 16
    # EPOCHS = 2
    # FEATURE_SIZE = 1000
    # future_steps = 100
    # lr = 0.0001
    # nhead = 10
    # num_layers = 2
    # test_size = 0.2
    # weight_decay = 1e-4

    # csv_path = r"E:\AB\ai_ml_apps_lab_github_2026\4Transformer\seasonality_csv_data\airline-passengers.csv"
    # INPUT_WINDOW = 10
    # BATCH_SIZE = 8
    # EPOCHS = 10
    # FEATURE_SIZE = 100
    # future_steps = 20
    # lr = 0.0001
    # nhead = 10
    # num_layers = 2
    # test_size = 0.2
    # weight_decay = 1e-4

    csv_path = r"E:\AB\ai_ml_apps_lab_github_2026\4Transformer\seasonality_csv_data\oil.csv"
    INPUT_WINDOW = 50
    BATCH_SIZE = 8
    EPOCHS = 2
    FEATURE_SIZE = 128
    future_steps = 200
    lr = 0.0001
    nhead = 8
    num_layers = 4
    test_size = 0.2
    weight_decay = 1e-4


    # csv_path = r"E:\AB\ai_ml_apps_lab_github_2026\4Transformer\seasonality_csv_data\transactions.csv"
    # INPUT_WINDOW = 200
    # BATCH_SIZE = 16
    # EPOCHS = 1
    # FEATURE_SIZE = 100
    # future_steps = 1000
    # lr = 0.001
    # nhead = 10
    # num_layers = 2
    # test_size = 0.2
    # weight_decay = 1e-4



    features_scaled, signal, df, features, scaler, feature_columns = date_features(csv_path)
    X, y, INPUT_FEATURES = sequence_data(features_scaled, INPUT_WINDOW)
    train_loader, test_loader = train_test_dataset(X, y, test_size, BATCH_SIZE, shuffle=False)
    
    # MODEL, LOSS, OPTIMIZER
    model = TransformerModel(
        INPUT_FEATURES=INPUT_FEATURES,
        FEATURE_SIZE=FEATURE_SIZE,
        nhead=nhead,
        num_layers=num_layers
    ).to(device)


    model = train_model(model, train_loader, EPOCHS, lr, weight_decay)
    test_predictions_inv, test_real_inv =test_model(model, test_loader, scaler, features_scaled)
    predictions, real_values = predict_future(model, X, features_scaled, scaler, df, feature_columns, features, future_steps)
    plot_results(predictions, real_values, INPUT_WINDOW, future_steps)

