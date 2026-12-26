# Transformer Time Series Forecasting Application

An interactive Streamlit application for time-series forecasting using PyTorch. Implements a Transformer Encoder architecture for one-step-ahead prediction and recursive autoregressive forecasting. Supports log-return prediction, empirical prediction intervals, model evaluation, and configurable training and forecasting parameters.

**Intended use:** This application is intended for financial-market analysis and trading-related experimentation. It is not specifically designed to identify or forecast recurring seasonal patterns. Forecasts are estimates, not trading signals or financial advice. Validate the model on your own data before using its results in trading decisions.

---
## Main Features

* Upload CSV time-series datasets

* Automatic date feature engineering:
    * year
    * month
    * day (for daily and higher-frequency data)
    * weekday (for daily and higher-frequency data)

* Interactive Streamlit UI:
    * Select date column
    * Select numerical target column
    * Configure forecasting parameters
    * Tune Transformer architecture
    * Enable or disable log-return prediction

* Built-in:
    * One-step-ahead Transformer training
    * Chronological training, validation, and test splits
    * Early stopping and gradient clipping
    * Model evaluation using MAE and RMSE
    * Recursive autoregressive future prediction
    * Empirical 50% prediction interval using validation residuals

* Visualization:
    * Actual vs historical prediction curves
    * Future forecast visualization
    * Lower and upper prediction-bound curves
    * Interactive Streamlit chart with mouse-hover values
    * Training and validation loss history

* Export forecast results as CSV

---
## Repository Structure

```bash
images/
seasonality_csv_data/
src/
    streamlit_app.py                    # Streamlit UI
    transformer_timeseries_pipeline.py  # Transformer forecasting pipeline (OOP)

requirements.txt
README.md
```

---
## Installation

Use Python 3.11 or later.

```bash
python -m pip install -r requirements.txt
```

---
## Run Application

```bash
python -m streamlit run .\src\streamlit_app.py

Open: http://localhost:8501
```

---
## Usage

### (a) Upload your CSV time-series dataset

![APP](images/app1.png)

---

### (b) Select columns

* Date column
* Numerical target column

![APP](images/app2.png)

---

### (c) Run forecasting to view evaluation metrics and visualize the results, then fine-tune the parameters if needed

![APP](images/app3.png)

---

### (d) Download forecast CSV file

![APP](images/app4.png)

---
## Key Parameters

* Sequence length
* Batch size
* Model dimension
* Feedforward dimension
* Attention heads
* Transformer layers
* Maximum epochs
* Early stopping patience
* Forecast horizon
* Learning rate
* Weight decay
* Dropout
* Test size
* Random seed
* Use log returns

---
## Transformer Forecasting — Parameter Guide

Recommended starting defaults for approximately 365 daily observations (about one year). These are the defaults in the current Streamlit interface and pipeline; they are starting values, so validate performance on your own data.

| **Parameter** | **Default** | **Role** | **Increase it** | **Decrease it** |
| --- | ---: | --- | --- | --- |
| Sequence Length | 30 | Number of past time steps used as model input. | Uses more historical context; may capture slower patterns. | Focuses more on recent patterns; may miss longer patterns. |
| Batch Size | 16 | Number of samples processed before each weight update. | Smoother updates and fewer updates per epoch; uses more memory. | More frequent, noisier updates; uses less memory. |
| Model Dimension (d_model) | 32 | Width of the Transformer representations; controls model capacity. | More learning capacity and computation; may overfit small datasets. | Smaller, simpler model; may underfit if too small. |
| Feedforward Dimension | 1024 | Width of the Transformer's internal feedforward network. | Can learn more complex transformations; increases parameters. | Reduces model complexity and computation. |
| Attention Heads | 4 | Number of attention heads that examine relationships in the sequence. | Allows more attention patterns, provided d_model is divisible by this value. | Fewer attention heads; simpler attention structure. |
| Transformer Layers | 1 | Number of Transformer encoder blocks stacked together. | More model depth and complexity; greater overfitting risk. | Simpler model; may not capture complex patterns. |
| Epochs (maximum) | 40 | Maximum number of complete passes through the training data. | Allows more training; early stopping may end training sooner. | Less training; may stop before the model learns enough. |
| Early Stopping Patience | 8 | Number of epochs without validation improvement before stopping. | Waits longer before stopping training. | Stops sooner when validation loss does not improve. |
| Future Forecast Steps | 30 | Number of future time steps predicted recursively. | Produces a longer forecast, usually with greater uncertainty. | Produces a shorter forecast, generally easier to predict. |
| Learning Rate | 0.0001 | Controls the size of each optimizer weight update. | Faster learning, but training may become unstable. | Slower, more gradual learning. |
| Weight Decay | 0.0001 | Regularizes model weights to discourage overly large values. | Stronger regularization; may reduce overfitting. | Weaker regularization; may increase overfitting risk. |
| Dropout | 10% | Randomly drops a fraction of activations during training. | Stronger regularization; too much can cause underfitting. | Weaker regularization; may increase overfitting. |
| Test Size | 20% | Fraction of the dataset reserved for final testing. | More test observations, fewer for training. | More training observations, fewer for testing. |
| Random Seed | 42 | Controls random initialization and data-loader randomness for reproducibility. | Changes the random sequence; no inherent performance improvement. | Also changes the random sequence; no inherent performance improvement. |
| Use Log Returns | Enabled | Predicts relative changes instead of absolute target values. | Enable for strictly positive price or value series when relative changes are appropriate. | Disable for zero or negative values, or when predicting absolute values directly. |

**Tuning tip:** Change one or two parameters at a time and compare validation performance. For small datasets, larger models do not automatically produce better forecasts. Attention heads must divide Model Dimension evenly (32 ÷ 4 = 8).

---
## Outputs

### Forecasting Metrics

* MAE (Mean Absolute Error)
* RMSE (Root Mean Squared Error)

### Forecast Visualization

* Actual values
* Historical one-step-ahead predictions
* Future recursive forecast
* Lower and upper curves for the empirical 50% prediction interval

### Forecast Data

* Date
* Step
* Forecast
* Lower 50% interval
* Upper 50% interval

---
## Notes

* Dataset must contain:
    * A parseable date column
    * A numerical target column
    * One observation per date (duplicate dates must be resolved before forecasting)

* Data preparation:
    * Invalid dates and non-numeric target values are removed.
    * Observations are sorted chronologically before training.
    * Year and month are used as calendar features. Day and weekday are also included for daily and higher-frequency data.

* Log-return prediction:
    * Enabled by default; can be disabled in the Streamlit sidebar.
    * Predicts relative changes instead of absolute price levels.
    * Requires strictly positive target values.
    * Prices are reconstructed by compounding predicted log returns.

* Evaluation:
    * The dataset is split chronologically. A validation portion is taken from the training period for early stopping; the final chronological portion is reserved for testing.
    * Test MAE and RMSE use rolling one-step-ahead predictions on the held-out test period.
    * Future forecasts are recursive: each predicted value is fed back into the model for the next step.
    * The empirical 50% prediction interval is generated by bootstrapping validation residuals using 250 simulated paths. It is an uncertainty estimate, not a guarantee of coverage.

* The Streamlit forecast chart uses the native interactive `st.line_chart()` display. The lower and upper prediction bounds are shown as separate curves; the Streamlit chart does not display a shaded band.

* The pipeline also includes a Matplotlib forecast plot for standalone use; that plot can display the prediction interval as a shaded region.

* Supports daily and monthly time series, provided the dataset has enough valid observations for the selected sequence length and test size. Future dates are inferred from the date sequence where possible.

* The model uses calendar date features, but it does not include dedicated seasonal decomposition or seasonal differencing. It is not specifically designed to forecast recurring seasonal patterns.

* The trained model is kept in memory during the application run; model weights are not automatically saved to disk.

* All computations are implemented using PyTorch.

* CUDA acceleration is automatically enabled if available.

---
## Example Applications

* Cryptocurrency price analysis
* Stock and foreign-exchange price analysis
* Commodity price analysis
* Financial-market time-series research

---
