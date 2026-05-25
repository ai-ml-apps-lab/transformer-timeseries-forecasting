# Transformer Time Series Forecasting App

Interactive Streamlit application for Transformer-based time series forecasting using PyTorch.
Supports recursive autoregressive forecasting using a Transformer Encoder architecture with configurable forecasting and training parameters.

Ideal for:
* Time series forecasting experiments
* Deep learning demonstrations
* Educational purposes
* Rapid prototyping

---

## Main Features

* Upload CSV time series datasets

* Transformer-based forecasting:
    * Transformer Encoder architecture
    * Recursive autoregressive prediction
    * One-step-ahead forecasting
    * Multi-step future forecasting

* Automatic date feature engineering:
    * year
    * month
    * day
    * weekday

* Interactive Streamlit UI:
    * Select date column
    * Select target column
    * Configure forecasting parameters
    * Tune Transformer architecture

* Built-in:
    * Training + testing pipeline
    * Recursive future prediction
    * GPU support (CUDA)

* Visualization:
    * Real vs predicted curves
    * Future forecast visualization

* Export forecast results as CSV

---

## Repository Structure

```bash
images/

app.py                              # Streamlit UI
transformer_timeseries_pipeline.py  # Transformer forecasting pipeline (OOP)

requirements.txt
README.md
```

---

## Installation

```bash
python 3.11

pip install -r requirements.txt
```

---

## Run Application

```bash
python -m streamlit run .\src\app.py
```

Open:

```bash
http://localhost:8501
```

---

## Streamlit Cloud Deployment

1. Push repository to GitHub

2. Open:

```bash
https://share.streamlit.io
```

3. Connect GitHub repository

4. Select:

```bash
app.py
```

5. Deploy application

---

## Usage

### (a) Upload your CSV time series dataset

Dataset should contain:
* Date column
* Target variable column

Example:

| Date | Temp |
|------|------|
| 2020-01-01 | 25.4 |

![APP](images/app1.png)

---

### (b) Select columns

* Date column
* Target column

![APP](images/app2.png)

---

### (c) Configure Transformer parameters

* Sequence length
* Feedforward dimension
* Attention heads
* Transformer layers
* Forecast horizon
* Learning rate
* Batch size
* Epochs

![APP](images/app3.png)

---

### (d) Run forecasting and evaluate results

Visualize:
* Real signal
* Historical predictions
* Future forecasts

![APP](images/app4.png)

---

### (e) Download forecast CSV

Export predictions and future forecasts for further analysis.

![APP](images/app5.png)

---

## Key Parameters

### Forecasting

* `sequence_length`
    * Historical window size used for forecasting

* `future_steps`
    * Number of future predictions

---

### Transformer Architecture

* `dim_feedforward`
    * Embedding / hidden dimension size

* `nhead`
    * Number of attention heads

* `num_layers`
    * Number of Transformer encoder layers

---

### Training

* `lr`
    * Learning rate

* `batch_size`

* `epochs`

* `weight_decay`

* `seed`
    * Reproducibility random seed

---

## Outputs

### Forecasting Metrics

* MAE (Mean Absolute Error)

---

### Forecast Visualization

* Real signal
* Historical predictions
* Future forecast trend

---

## Notes

* Dataset must contain:
    * Date column
    * Numerical target column

* Supports:
    * Daily time series
    * Monthly time series

* Recursive autoregressive forecasting predicts one future step at a time and feeds predictions back into the model.

* All computations are implemented using PyTorch.

* CUDA acceleration is automatically enabled if available.

---

## Example Applications

* Weather forecasting
* Oil price forecasting
* Energy demand prediction
* Financial time series analysis
* Seasonal forecasting

---

## Requirements

Main libraries:

```bash
torch
streamlit
pandas
numpy
matplotlib
scikit-learn
```

Install all dependencies:

```bash
pip install -r requirements.txt
```

---

## License

MIT License