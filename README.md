# 📈 Stock Price Prediction using LSTM

## Overview

This project predicts the future closing price of Tesla (TSLA) stock using a Long Short-Term Memory (LSTM) deep learning model. Historical stock data is downloaded from Yahoo Finance, stored permanently in an SQLite database, preprocessed, and then used to train the model.

The project demonstrates the complete machine learning workflow from data collection to prediction.

---

## Features

- Download historical stock data using Yahoo Finance
- Store stock data permanently using SQLite
- Data preprocessing and cleaning
- Normalize data using MinMaxScaler
- Create 60-day sliding window sequences
- Build and train an LSTM model
- Evaluate the model using RMSE, MAE, and R² Score
- Predict future stock prices
- Save the trained model and scaler

## Technologies Used

- Python
- TensorFlow / Keras
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- SQLite
- yfinance
- Joblib

## Project Workflow

1. Download historical Tesla stock data.
2. Store the downloaded data in an SQLite database.
3. Read the data from SQLite.
4. Remove missing values.
5. Normalize the closing prices using MinMaxScaler.
6. Create 60-day sequences for training.
7. Split the dataset into training and testing sets.
8. Train the LSTM model.
9. Evaluate the model using RMSE, MAE, and R².
10. Predict future stock prices.
11. Save the trained model and predictions.

## Model Architecture

- Input Layer
- LSTM Layer (64 Units)
- Dropout Layer (20%)
- LSTM Layer (64 Units)
- Dropout Layer (20%)
- Dense Layer (ReLU)
- Output Layer

## Evaluation Metrics

The model is evaluated using:

- RMSE (Root Mean Squared Error)
- MAE (Mean Absolute Error)
- R² Score

These metrics help measure how closely the predicted prices match the actual stock prices.

## Project Files

```
LSTM_SQLite_Learning_Notebook.ipynb
stocks.db
stock_lstm_model.keras
scaler.pkl
README.md
requirements.txt
```

## Future Improvements

- Support multiple stock symbols
- Add technical indicators (SMA, EMA, RSI)
- Develop a Streamlit web application
- Predict multiple future days

## Author

**Sriram Somanath**

Machine Learning | Python | Deep Learning