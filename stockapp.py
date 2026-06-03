import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from ta.momentum import RSIIndicator
import torch.nn as nn
import torch
from sklearn.preprocessing import MinMaxScaler

# ------------------ LSTM Model ------------------
class StockPredictor(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(StockPredictor, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])  # Take the last output
        return out

# ------------------ Fetch Stock Data ------------------
def fetch_stock_data(stock):
    try:
        df = yf.download(stock, period="2y", interval="1d", auto_adjust=True)
        
        if "Close" in df:
            df["RSI"] = RSIIndicator(df["Close"].squeeze(), window=14).rsi()
        else:
            df["RSI"] = np.nan  # Handle missing Close prices

        return df
    except Exception as e:
        st.error(f"Error fetching data for {stock}: {e}")
        return pd.DataFrame()

# ------------------ Data Preprocessing ------------------
def prepare_data(df):
    df = df[["Close", "RSI"]].dropna()
    
    scaler = MinMaxScaler(feature_range=(0, 1))
    df_scaled = scaler.fit_transform(df)
    
    X, y = [], []
    window_size = 60  # Use last 60 days to predict the next day
    for i in range(len(df_scaled) - window_size):
        X.append(df_scaled[i : i + window_size])
        y.append(df_scaled[i + window_size, 0])  # Predict "Close" price
    
    X, y = np.array(X), np.array(y)
    
    X = torch.tensor(X, dtype=torch.float32)
    y = torch.tensor(y, dtype=torch.float32).view(-1, 1)  # Fix shape issue
    
    return X, y, scaler

# ------------------ Predict Next 5 Days ------------------
def predict_future(model, data, scaler, steps=5, last_date=None):
    try:
        last_window = data[-1].unsqueeze(0)  # Get last 60 days
        future_predictions = []

        for _ in range(steps):
            with torch.no_grad():
                pred = model(last_window).item()
            future_predictions.append([pred, 0.5])  # Ensure shape (N, 2)

            # Shift window and add new prediction
            new_data = torch.tensor([[[pred, 0.5]]], dtype=torch.float32)
            last_window = torch.cat([last_window[:, 1:, :], new_data], dim=1)

        future_predictions = np.array(future_predictions)  # Shape (5,2)
        future_prices = scaler.inverse_transform(future_predictions)[:, 0]  # Extract Close prices

        # Generate future dates from last known date
        future_dates = pd.date_range(start=last_date, periods=steps+1, freq='B')[1:]

        return future_dates, future_prices

    except Exception as e:
        st.error(f"Prediction error: {e}")
        return [], []

# ------------------ Streamlit UI ------------------
st.title("Future Stocks Price Prediction")

stocks = st.text_area("Enter Stock Symbols (comma-separated, max 100)", "AAPL,TSLA,GOOG,MSFT,NFLX").split(",")

if stocks:
    stocks = [s.strip().upper() for s in stocks if s.strip()]
    stocks = stocks[:100]  # Limit to 100 stocks

    for stock in stocks:
        df = fetch_stock_data(stock)

        if df.empty:
            st.warning(f"Data not found for {stock}")
            continue

        st.subheader(f"Stock Data for {stock}")

        # Show Past 5 Days Actual Prices
        past_5_days = df[["Close"]].tail(5).reset_index()
        past_5_days.columns = ["Date", "Actual Close Price"]
        past_5_days.set_index("Date", inplace=True)
        st.subheader(f"Past 5 Days Actual Prices for {stock}")
        st.dataframe(past_5_days)

        # Train Model
        X, y, scaler = prepare_data(df)

        if len(X) == 0 or len(y) == 0:
            st.warning(f"Not enough data for {stock}. Skipping...")
            continue

        model = StockPredictor(input_size=2, hidden_size=50, output_size=1)
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

        # Training
        for epoch in range(100):
            model.train()
            optimizer.zero_grad()
            output = model(X)
            loss = criterion(output, y)
            loss.backward()
            optimizer.step()

        # Predict Next 5 Days with Correct Dates
        future_dates, future_prices = predict_future(model, X, scaler, steps=5, last_date=df.index[-1])

        if len(future_prices) == 0:
            st.warning(f"Could not predict future prices for {stock}.")
            continue

        # Display Future Predictions in Table
        future_df = pd.DataFrame({"Date": future_dates, "Predicted Close Price": future_prices})
        future_df.set_index("Date", inplace=True)
        st.subheader(f"Next 5 Days Predicted Prices for {stock}")
        st.dataframe(future_df)

        # Plot Actual & Predicted Prices on Correct Timeline
        fig = go.Figure()

        # Add past 5 days' actual prices
        fig.add_trace(go.Scatter(
            x=past_5_days.index, y=past_5_days["Actual Close Price"], 
            mode="lines+markers", name=f"{stock} Past 5 Days Actual Price", line=dict(color='blue')
        ))

        # Add next 5 days' predicted prices
        fig.add_trace(go.Scatter(
            x=future_df.index, y=future_df["Predicted Close Price"], 
            mode="lines+markers", name=f"{stock} Next 5 Days Predicted Price", line=dict(color='red', dash='dot')
        ))

        st.plotly_chart(fig)

st.success("App loaded successfully with multi-stock predictions!")