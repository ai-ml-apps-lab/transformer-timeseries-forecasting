# Transformer Time Series Forecasting App

Interactive Streamlit application for Transformer-based time series forecasting using PyTorch.
Supports recursive autoregressive forecasting using a Transformer Encoder architecture with configurable forecasting and training parameters.

---
## Main Features

* Upload CSV time series datasets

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

* Visualization:
    * Real vs predicted curves
    * Future forecast visualization

* Export forecast results as CSV

---

## Repository Structure

```bash
images/
seasonality_csv_data/
src/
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

Open: http://localhost:8501
```

---
## Usage

### (a) Upload your CSV time series dataset

![APP](images/app1.png)

---

### (b) Select columns

* Date column
* Target column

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
* Feedforward dimension
* Attention heads
* Transformer layers
* Forecast horizon
* Learning rate
* Batch size
* Epochs
* Weight decay

---
## Outputs

### Forecasting Metrics
* MAE (Mean Absolute Error)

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