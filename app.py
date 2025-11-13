import numpy as np
import pandas as pd
import yfinance as yf
from keras.models import load_model
import streamlit as st
import matplotlib.pyplot as plt
import pickle
import os

st.header('Stock Market Predictor')

# Stock categories
stock_categories = {
    'Large Cap': ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA', 'META', 'NVDA', 'BRK-B', 'UNH', 'JNJ'],
    'Mid Cap': ['ROKU', 'CRWD', 'NET', 'DDOG', 'ZM', 'PTON', 'SNAP', 'TWLO', 'OKTA', 'ZS'],
    'Small Cap': ['SPCE', 'PLTR', 'CLOV', 'AMC', 'GME', 'BB', 'NOK', 'SNDL']
}

# Category selection
category = st.selectbox('Select Stock Category', list(stock_categories.keys()))

# Stock selection within category
stock = st.selectbox('Select Stock Symbol', stock_categories[category])

# Manual input option
manual_stock = st.text_input('Or enter custom stock symbol', '')
if manual_stock:
    stock = manual_stock.upper()

@st.cache_resource
def load_stock_model(stock_symbol):
    """Load model and scaler for specific stock"""
    model_path = f'models/{stock_symbol}/model.keras'
    scaler_path = f'models/{stock_symbol}/scaler.pkl'
    
    if os.path.exists(model_path) and os.path.exists(scaler_path):
        model = load_model(model_path)
        with open(scaler_path, 'rb') as f:
            scaler = pickle.load(f)
        return model, scaler
    return None, None

# Load model for selected stock
model, scaler = load_stock_model(stock)
if model is None:
    st.warning(f"Model not found for {stock}! Using default GOOGL model or run train_multiple_models.py")
    # Fallback to GOOGL or show error
    model, scaler = load_stock_model('GOOGL')
    if model is None:
        st.error("No models found! Please run train_multiple_models.py first.")
        st.stop()
start = '2015-01-01'
end = '2024-12-31'

# Download data with error handling
try:
    data = yf.download(stock, start, end)
    if data.empty:
        st.error(f"No data found for {stock}")
        st.stop()
except Exception as e:
    st.error(f"Error downloading data for {stock}: {e}")
    st.stop()

# Display stock info
st.subheader(f'Stock Data for {stock}')

# Add stock metrics
col1, col2, col3, col4 = st.columns(4)
with col1:
    current_price = float(data.Close.iloc[-1])
    st.metric('Current Price', f'${current_price:.2f}')
with col2:
    price_change = float(data.Close.iloc[-1] - data.Close.iloc[-2])
    st.metric('Daily Change', f'${price_change:.2f}', f'{price_change:.2f}')
with col3:
    pct_change = (price_change / float(data.Close.iloc[-2])) * 100
    st.metric('% Change', f'{pct_change:.2f}%')
with col4:
    volume = int(data.Volume.iloc[-1])
    st.metric('Volume', f'{volume:,.0f}')

st.write(data.tail(10))  # Show last 10 days

data_train = pd.DataFrame(data.Close[0: int(len(data)*0.80)])
data_test = pd.DataFrame(data.Close[int(len(data)*0.80): len(data)])

# Prepare test data
data_train = pd.DataFrame(data.Close[0: int(len(data)*0.80)])
data_test = pd.DataFrame(data.Close[int(len(data)*0.80): len(data)])

pas_100_days = data_train.tail(100)
data_test = pd.concat([pas_100_days, data_test], ignore_index=True)
data_test_scale = scaler.transform(data_test)  # Use transform, not fit_transform

# Moving averages
ma_50_days = data.Close.rolling(50).mean()
ma_100_days = data.Close.rolling(100).mean()
ma_200_days = data.Close.rolling(200).mean()

st.subheader('Price vs Moving Averages')
fig1 = plt.figure(figsize=(12,8))
plt.plot(data.index, data.Close, 'b-', label='Close Price', linewidth=1)
plt.plot(data.index, ma_50_days, 'r-', label='50-day MA', alpha=0.7)
plt.plot(data.index, ma_100_days, 'orange', label='100-day MA', alpha=0.7)
plt.plot(data.index, ma_200_days, 'purple', label='200-day MA', alpha=0.7)
plt.title(f'{stock} - Price vs Moving Averages')
plt.xlabel('Time')
plt.ylabel('Price ($)')
plt.legend()
plt.grid(True, alpha=0.3)
st.pyplot(fig1)

# Volume chart
st.subheader('Trading Volume')
fig2 = plt.figure(figsize=(12,4))
volume_data = data.Volume.values.flatten()
plt.plot(volume_data, color='blue', alpha=0.7)
plt.fill_between(range(len(volume_data)), volume_data, alpha=0.3, color='lightblue')
plt.title(f'{stock} - Trading Volume')
plt.xlabel('Time')
plt.ylabel('Volume')
plt.grid(True, alpha=0.3)
st.pyplot(fig2)

x = []
y = []

for i in range(100, data_test_scale.shape[0]):
    x.append(data_test_scale[i-100:i])
    y.append(data_test_scale[i,0])

x,y = np.array(x), np.array(y)

predict = model.predict(x)

scale = 1/scaler.scale_

predict = predict * scale
y = y * scale

# Calculate prediction accuracy
mae = np.mean(np.abs(y - predict.flatten()))
rmse = np.sqrt(np.mean((y - predict.flatten())**2))
mape = np.mean(np.abs((y - predict.flatten()) / y)) * 100

# Display accuracy metrics
st.subheader('Model Performance')
col1, col2, col3 = st.columns(3)
with col1:
    st.metric('MAE (Mean Absolute Error)', f'${mae:.2f}')
with col2:
    st.metric('RMSE (Root Mean Square Error)', f'${rmse:.2f}')
with col3:
    st.metric('MAPE (Mean Absolute Percentage Error)', f'{mape:.2f}%')

st.subheader('Actual vs Predicted Prices')
fig4 = plt.figure(figsize=(12,8))
plt.plot(y, 'g-', label='Actual Price', linewidth=2, alpha=0.8)
plt.plot(predict, 'r--', label='Predicted Price', linewidth=2, alpha=0.8)
plt.title(f'{stock} - Actual vs Predicted Prices')
plt.xlabel('Time Period')
plt.ylabel('Price ($)')
plt.legend()
plt.grid(True, alpha=0.3)
st.pyplot(fig4)

# Add model confidence indicator
if mape < 5:
    st.success(f"🎯 High Accuracy Model (MAPE: {mape:.2f}%)")
elif mape < 10:
    st.info(f"📊 Good Accuracy Model (MAPE: {mape:.2f}%)")
else:
    st.warning(f"⚠️ Moderate Accuracy Model (MAPE: {mape:.2f}%)")