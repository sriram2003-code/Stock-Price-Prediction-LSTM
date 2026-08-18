import sqlite3
import joblib
import numpy as np
import pandas as pd
import yfinance as yf

from fastapi import FastAPI
from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler


# Create FastAPI application
app = FastAPI(title="TSLA Stock Price Prediction")


# Load saved model and scaler
model = load_model("stock_lstm_model.keras")
scaler = joblib.load("scaler.pkl")


# Home page
@app.get("/")
def home():
    return {
        "message": "TSLA Stock Price Prediction API",
        "docs": "/docs"
    }


# Prediction
@app.get("/predict")
def predict():

    # Connect to SQLite database
    conn = sqlite3.connect("stocks.db")

    # Read TSLA data from SQLite
    df = pd.read_sql("SELECT * FROM Tesla", conn)

    conn.close()

    # Rename columns just like your notebook
    df.columns = ["Date", "Close", "High", "Low", "Open", "Volume"]

    # Keep only Close price
    df = df[["Close"]].dropna()

    # Take the last 60 days
    last_60 = df.tail(60)

    # Scale the data
    scaled = scaler.transform(last_60)

    # Reshape for LSTM
    X = scaled.reshape(1, 60, 1)

    # Predict
    prediction = model.predict(X, verbose=0)

    # Convert back to original price
    future = scaler.inverse_transform(prediction)

    predicted_price = float(future[0][0])

    return {
        "stock": "TSLA",
        "predicted_price": round(predicted_price, 2)
    }
