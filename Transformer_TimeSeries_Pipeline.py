# Transformer recursive autoregressive time series forecasting pipeline (predict only 1-step ahead)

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



# TRANSFORMER MODEL
class TransformerModel(nn.Module):

    def __init__(self, input_features=3, feature_size=128, nhead=8, num_layers=4):

        super().__init__()

        self.input_layer = nn.Linear(
            input_features,
            feature_size
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=feature_size, #embedding dimension
            nhead=nhead, #number of attention heads
            batch_first=True #(batch, seq_len, features)
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer, #stacking multiple layers
            num_layers=num_layers 
        )

        self.output_layer = nn.Linear(
            feature_size,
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


class TransformerForecastPipeline:

    def __init__(
        self,
        csv_path,
        input_window=50,
        batch_size=8,
        epochs=10,
        feature_size=128,
        future_steps=100,
        lr=0.0001,
        nhead=8,
        num_layers=4,
        test_size=0.2,
        weight_decay=1e-4,
        seed=0
    ):

        self.csv_path = csv_path

        self.input_window = input_window
        self.batch_size = batch_size
        self.epochs = epochs
        self.feature_size = feature_size
        self.future_steps = future_steps
        self.lr = lr
        self.nhead = nhead
        self.num_layers = num_layers
        self.test_size = test_size
        self.weight_decay = weight_decay
        self.seed = seed

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.set_seed(self.seed)

    @staticmethod
    def set_seed(seed=0):
    
        random.seed(seed)
        np.random.seed(seed)

        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    # LOAD DATA
    def date_features(self):

        df = pd.read_csv(self.csv_path)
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

        self.features_scaled = features_scaled
        self.real_values = signal
        self.df = df
        self.features = features
        self.scaler = scaler
        self.feature_columns = feature_columns

    def sequence_data(self):
        X = []
        y = []

        for i in range(
            len(self.features_scaled)
            - self.input_window
            - 1
        ):

            seq_x = self.features_scaled[
                i : i + self.input_window
            ]

            seq_y = self.features_scaled[
                i + self.input_window :
                i + self.input_window + 1,
                0:1
            ]

            X.append(seq_x)
            y.append(seq_y)

        X = np.array(X, dtype=np.float32)
        y = np.array(y, dtype=np.float32)

        print("X shape:", X.shape)
        print("y shape:", y.shape)

        self.X = X
        self.y = y
        self.input_features = X.shape[2]


    # TRAIN / TEST SPLIT
    def train_test_dataset(self):

        X_train, X_test, y_train, y_test = train_test_split(
            self.X,
            self.y,
            test_size=self.test_size,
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
            batch_size=self.batch_size,
            shuffle=True
        )

        test_loader = DataLoader(
            test_dataset,
            batch_size=self.batch_size,
            shuffle=False
        )

        self.train_loader = train_loader
        self.test_loader = test_loader

    def build_model(self):
 
        # MODEL, LOSS, OPTIMIZER
        self.model = TransformerModel(
            input_features=self.input_features,
            feature_size=self.feature_size,
            nhead=self.nhead,
            num_layers=self.num_layers
        ).to(self.device)

    # TRAINING
    def train_model(self):

        criterion = nn.MSELoss()

        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay
        )

        for epoch in range(self.epochs):

            self.model.train()

            total_loss = 0

            for X_batch, y_batch in self.train_loader:

                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device)

                optimizer.zero_grad()

                output = self.model(X_batch)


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
                f"Loss: {total_loss/len(self.train_loader):.6f}"
            )


    # TEST PREDICTION + ACCURACY
    def test_model(self):

        self.model.eval()

        test_predictions = []
        test_real = []

        with torch.no_grad():

            for X_batch, y_batch in self.test_loader:

                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device)

                output = self.model(X_batch)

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


        test_predictions_inv = self.scaler.inverse_transform(
            np.concatenate(
                [test_predictions, np.zeros((test_predictions.shape[0], self.features_scaled.shape[1] - 1))],
                axis=1
            )
        )[:, 0]

        test_real_inv = self.scaler.inverse_transform(
            np.concatenate(
                [test_real, np.zeros((test_real.shape[0], self.features_scaled.shape[1] - 1))],
                axis=1
            )
        )[:, 0]


        # ACCURACY METRICS
        mae = mean_absolute_error(
            test_real_inv,
            test_predictions_inv
        )

        print("\nTEST RESULTS")
        print(f"MAE  : {mae:.6f}")

        self.test_predictions_inv = test_predictions_inv
        self.test_real_inv = test_real_inv

    # SCALE FUNCTION
    @staticmethod
    def scale_feature(value, mean_value, std_value):
        return (value - mean_value) / std_value if std_value != 0 else 0

    # PREDICT + FUTURE FORECAST + PLOT
    def predict_future(self):

        self.model.eval()

        predictions = []

        with torch.no_grad():

            # Predict over real data
            for i in range(len(self.X)):

                seq = torch.tensor(
                    self.X[i],
                    dtype=torch.float32
                ).unsqueeze(0).to(self.device)

                output = self.model(seq)

                pred = output[0, 0].item() 

                predictions.append(pred)


            # Future Forecast
            current_seq = torch.tensor(
                self.X[-1],
                dtype=torch.float32
            ).unsqueeze(0).to(self.device)



        # FUTURE DATE FEATURES
        last_date = self.df['Date'].iloc[-1]


        # GET SCALER LIMITS ONCE
        mean_vals = np.mean(self.features, axis=0)
        std_vals = np.std(self.features, axis=0)

        temp_mean, temp_std = mean_vals[0], std_vals[0]
        year_mean, year_std = mean_vals[1], std_vals[1]
        month_mean, month_std = mean_vals[2], std_vals[2]
        if 'day' in self.feature_columns:
            day_mean, day_std = mean_vals[3], std_vals[3]
            weekday_mean, weekday_std = mean_vals[4], std_vals[4]



        # FUTURE PREDICTION LOOP
        for step in range(self.future_steps):

            output = self.model(current_seq)

            next_value = output[0, 0].item()

            predictions.append(next_value)

            if 'day' in self.feature_columns:
                future_date = last_date + pd.Timedelta(days=step + 1)

            else:
                future_date = last_date + pd.DateOffset(months=step + 1)

            # create next feature vector
            year = future_date.year
            month = future_date.month
            if 'day' in self.feature_columns:
                day = future_date.day
                weekday = future_date.weekday()

            next_features = []

            # year = future_date.year
            # month = future_date.month
            # feats = [next_value, year, month]
            # if 'day' in self.feature_columns:
            #     day = future_date.day
            #     weekday = future_date.weekday()
            #     feats += [day, weekday]
            
            # scaled = scaler.transform(np.array([feats]))[0]
            # next_features = scaled.tolist()


            year_scaled = self.scale_feature(year, year_mean, year_std)
            month_scaled = self.scale_feature(month, month_mean, month_std)
            next_features = [next_value, year_scaled, month_scaled]

            if 'day' in self.feature_columns:
                day_scaled = self.scale_feature(day, day_mean, day_std)
                weekday_scaled = self.scale_feature(weekday, weekday_mean, weekday_std)
                next_features += [day_scaled, weekday_scaled]

            next_input = torch.tensor(
                [[next_features]],  
                dtype=torch.float32
            ).to(self.device)

            current_seq = torch.cat(
                [
                    current_seq[:, 1:, :],
                    next_input
                ],
                dim=1
            )


        predictions = self.scaler.inverse_transform(
            np.concatenate(
                [np.array(predictions).reshape(-1, 1), np.zeros((len(predictions), self.features.shape[1] - 1))],
                axis=1
            )
        )[:, 0] 

        self.predictions = predictions

    # PLOT
    def plot_results(self):
            
        plt.figure(figsize=(15, 5))

        # ---------------------------------
        # REAL SIGNAL
        # ---------------------------------

        plt.plot(
            self.real_values,
            color="blue",
            label="Real"
        )

        # ---------------------------------
        # HISTORICAL PREDICTIONS
        # ---------------------------------

        hist_preds = self.predictions[:-self.future_steps]

        pred_plot = np.full(
            len(self.real_values),
            np.nan
        )

        pred_plot[
            self.input_window:
            self.input_window + len(hist_preds)
        ] = hist_preds

        plt.plot(
            pred_plot,
            color="red",
            label="Predicted"
        )

        # ---------------------------------
        # FUTURE FORECAST
        # ---------------------------------

        future_preds = self.predictions[-self.future_steps:]

        future_x = np.arange(
            self.input_window + len(hist_preds) - 1,
            self.input_window + len(hist_preds) - 1 + self.future_steps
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

    def run(self):

        self.date_features()

        self.sequence_data()

        self.train_test_dataset()

        self.build_model()

        self.train_model()

        self.test_model()

        self.predict_future()

        self.plot_results()


if __name__ == "__main__":

    
    # =========================================================
    # PARAMETERS
    # =========================================================

    # config = {'csv_path': r"E:\AB\ai_ml_apps_lab_github_2026\4Transformer\seasonality_csv_data\daily-min-temperatures.csv",
    #           'input_window': 100,
    #           'batch_size': 16,
    #           'epochs': 2,
    #           'feature_size': 1000,
    #           'future_steps': 100,
    #           'lr': 0.0001,
    #           'nhead': 10,
    #           'num_layers': 2,
    #           'test_size': 0.2,
    #           'weight_decay': 1e-4,
    #           'seed': 0}

    # config = {'csv_path': r"E:\AB\ai_ml_apps_lab_github_2026\4Transformer\seasonality_csv_data\airline-passengers.csv",
    #           'input_window': 10,
    #           'batch_size': 8,
    #           'epochs': 10,
    #           'feature_size': 100,
    #           'future_steps': 20,
    #           'lr': 0.0001,
    #           'nhead': 10,
    #           'num_layers': 2,
    #           'test_size': 0.2,
    #           'weight_decay': 1e-4,
    #           'seed': 0}

    config = {'csv_path': r"E:\AB\ai_ml_apps_lab_github_2026\4Transformer\seasonality_csv_data\oil.csv",
              'input_window': 50,
              'batch_size': 8,
              'epochs': 2,
              'feature_size': 128,
              'future_steps': 200,
              'lr': 0.0001,
              'nhead': 8,
              'num_layers': 4,
              'test_size': 0.2,
              'weight_decay': 1e-4,
              'seed': 0}


    # config = {'csv_path': r"E:\AB\ai_ml_apps_lab_github_2026\4Transformer\seasonality_csv_data\transactions.csv",
    #           'input_window': 200,
    #           'batch_size': 16,
    #           'epochs': 1,
    #           'feature_size': 100,
    #           'future_steps': 1000,
    #           'lr': 0.001,
    #           'nhead': 10,
    #           'num_layers': 2,
    #           'test_size': 0.2,
    #           'weight_decay': 1e-4,
    #           'seed': 0}


    pipeline = TransformerForecastPipeline(**config)
    pipeline.run()