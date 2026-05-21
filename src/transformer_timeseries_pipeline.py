# Transformer recursive autoregressive time series forecasting pipeline (predict only 1-step ahead)
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import mean_absolute_error
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


# transformer model
class TransformerModel(nn.Module):

    def __init__(self, input_features=3, dim_feedforward=128, nhead=8, num_layers=4):

        super().__init__()

        self.input_layer = nn.Linear(
            input_features,
            dim_feedforward
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim_feedforward, #embedding dimension
            nhead=nhead, #number of attention heads
            batch_first=True #(batch, seq_len, features)
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer, #stacking multiple layers
            num_layers=num_layers 
        )

        self.output_layer = nn.Linear(
            dim_feedforward,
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
        date_col,
        target_col,
        sequence_length=50,
        batch_size=8,
        epochs=10,
        dim_feedforward=128,
        future_steps=100,
        lr=0.0001,
        nhead=8,
        num_layers=4,
        test_size=0.2,
        weight_decay=1e-4,
        seed=0
    ):

        self.csv_path = csv_path
        self.date_col = date_col
        self.target_col = target_col
        self.sequence_length = sequence_length
        self.batch_size = batch_size
        self.epochs = epochs
        self.dim_feedforward = dim_feedforward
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

    # load data
    def date_features(self):

        df = pd.read_csv(self.csv_path)
        df = df.dropna().reset_index(drop=True)

        df['Date'] = pd.to_datetime(df[self.date_col])

        # target
        signal = df[self.target_col].values.reshape(-1, 1)

        # DATE FEATURES
        # always available
        df['year'] = df['Date'].dt.year
        df['month'] = df['Date'].dt.month

        feature_columns = [self.target_col, 'year', 'month']

        # only add day + weekday if day exists in dataset
        if df['Date'].dt.day.nunique() > 1:

            df['day'] = df['Date'].dt.day
            df['weekday'] = df['Date'].dt.weekday

            feature_columns += ['day', 'weekday']

        features = df[feature_columns].values

        # simple scaling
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
            - self.sequence_length
            - 1
        ):

            seq_x = self.features_scaled[
                i : i + self.sequence_length
            ]

            seq_y = self.features_scaled[
                i + self.sequence_length :
                i + self.sequence_length + 1,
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


    # train / test split
    def train_test_dataset(self):

        X_train, X_test, y_train, y_test = train_test_split(
            self.X,
            self.y,
            test_size=self.test_size,
            shuffle=False
        )

        # data loader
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
 
        # model, loss, optimizer
        self.model = TransformerModel(
            input_features=self.input_features,
            dim_feedforward=self.dim_feedforward,
            nhead=self.nhead,
            num_layers=self.num_layers
        ).to(self.device)

    # training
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


    # test prediction + accuracy
    def test_model(self):

        self.model.eval()

        test_predictions = []
        test_real = []

        with torch.no_grad():

            for X_batch, y_batch in self.test_loader:

                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device)

                pred = self.model(X_batch)

                true = y_batch[:, -1, :] #(batch_size, 1)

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


        # accuracy metrics
        mae = mean_absolute_error(
            test_real_inv,
            test_predictions_inv
        )

        print("\nTEST RESULTS")
        print(f"MAE  : {mae:.6f}")

        self.test_predictions_inv = test_predictions_inv
        self.test_real_inv = test_real_inv

    # scale function
    @staticmethod
    def scale_feature(value, mean_value, std_value):
        return (value - mean_value) / std_value if std_value != 0 else 0

    # predict + future forecast + plot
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


        # future date features
        last_date = self.df['Date'].iloc[-1]

        # get scaler limits once
        mean_vals = np.mean(self.features, axis=0)
        std_vals = np.std(self.features, axis=0)

        temp_mean, temp_std = mean_vals[0], std_vals[0]
        year_mean, year_std = mean_vals[1], std_vals[1]
        month_mean, month_std = mean_vals[2], std_vals[2]
        if 'day' in self.feature_columns:
            day_mean, day_std = mean_vals[3], std_vals[3]
            weekday_mean, weekday_std = mean_vals[4], std_vals[4]


        # future prediction loop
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

    # plot forecast
    def plot_forecast(self, show=False):

        fig, ax = plt.subplots(
            figsize=(15, 5)
        )

        # -----------------------------------------------------
        # REAL VALUES
        # -----------------------------------------------------

        ax.plot(
            self.real_values,
            color="blue",
            label="Real"
        )

        # -----------------------------------------------------
        # HISTORICAL PREDICTIONS
        # -----------------------------------------------------

        hist_preds = self.predictions[
            :-self.future_steps
        ]

        pred_plot = np.full(
            len(self.real_values),
            np.nan
        )

        pred_plot[
            self.sequence_length:
            self.sequence_length + len(hist_preds)
        ] = hist_preds

        ax.plot(
            pred_plot,
            color="red",
            label="Predicted"
        )

        # -----------------------------------------------------
        # FUTURE FORECAST
        # -----------------------------------------------------

        future_preds = self.predictions[
            -self.future_steps:
        ]

        future_x = np.arange(
            self.sequence_length + len(hist_preds) - 1,
            self.sequence_length + len(hist_preds) - 1 + self.future_steps
        )

        ax.plot(
            future_x,
            future_preds,
            color="green",
            label="Future Forecast"
        )

        ax.set_xlabel("Time")

        ax.set_ylabel(self.target_col)

        ax.legend()

        ax.grid(True)

        if show:

            plt.show()

        return fig

    def run(self):

        self.date_features()
        self.sequence_data()
        self.train_test_dataset()
        self.build_model()
        self.train_model()
        self.test_model()
        self.predict_future()
        self.plot_forecast(show=True)


if __name__ == "__main__":

    # parameters

    # config = {'csv_path': r"E:\AB\ai_ml_apps_lab_github_2026\4Transformer\seasonality_csv_data\daily-min-temperatures.csv",
    #           'date_col': 'Date',
    #           'target_col': 'Temp',
    #           'sequence_length': 100,
    #           'batch_size': 16,
    #           'epochs': 2,
    #           'dim_feedforward': 1000,
    #           'future_steps': 100,
    #           'lr': 0.0001,
    #           'nhead': 10,
    #           'num_layers': 2,
    #           'test_size': 0.2,
    #           'weight_decay': 1e-4,
    #           'seed': 0}

    # config = {'csv_path': r"E:\AB\ai_ml_apps_lab_github_2026\4Transformer\seasonality_csv_data\airline-passengers.csv",
    #           'date_col': 'Date',
    #           'target_col': 'Temp',
    #           'sequence_length': 10,
    #           'batch_size': 8,
    #           'epochs': 10,
    #           'dim_feedforward': 100,
    #           'future_steps': 20,
    #           'lr': 0.0001,
    #           'nhead': 10,
    #           'num_layers': 2,
    #           'test_size': 0.2,
    #           'weight_decay': 1e-4,
    #           'seed': 0}

    config = {'csv_path': r"E:\AB\ai_ml_apps_lab_github_2026\4Transformer\seasonality_csv_data\oil.csv",
              'date_col': 'Date',
              'target_col': 'Temp',
              'sequence_length': 50,
              'batch_size': 8,
              'epochs': 2,
              'dim_feedforward': 128,
              'future_steps': 200,
              'lr': 0.0001,
              'nhead': 8,
              'num_layers': 4,
              'test_size': 0.2,
              'weight_decay': 1e-4,
              'seed': 0}


    # config = {'csv_path': r"E:\AB\ai_ml_apps_lab_github_2026\4Transformer\seasonality_csv_data\transactions.csv",
    #           'date_col': 'Date',
    #           'target_col': 'Temp',
    #           'sequence_length': 200,
    #           'batch_size': 16,
    #           'epochs': 1,
    #           'dim_feedforward': 100,
    #           'future_steps': 1000,
    #           'lr': 0.001,
    #           'nhead': 10,
    #           'num_layers': 2,
    #           'test_size': 0.2,
    #           'weight_decay': 1e-4,
    #           'seed': 0}


    pipeline = TransformerForecastPipeline(**config)
    pipeline.run()
