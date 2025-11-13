import numpy as np
import pandas as pd
import yfinance as yf
from keras.models import load_model
import streamlit as st
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pickle
import os
from datetime import datetime, timedelta

# Page configuration
st.set_page_config(
    page_title="📈 Stock Market AI Predictor",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for professional styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: 700;
        text-align: center;
        background: linear-gradient(90deg, #1f4e79, #2e8b57);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 2rem;
    }
    
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin: 0.5rem 0;
    }
    
    .accuracy-high { background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%); }
    .accuracy-good { background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%); }
    .accuracy-moderate { background: linear-gradient(135deg, #ffecd2 0%, #fcb69f 100%); color: #333; }
    
    .sidebar-info {
        background: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    
    .chart-container {
        background: white;
        padding: 1rem;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Header
st.markdown('<h1 class="main-header">📈 AI-Powered Stock Market Predictor</h1>', unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.markdown("## 🎯 Stock Selection")
    
    # Stock categories
    stock_categories = {
        'Large Cap 🏢': ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA', 'META', 'NVDA', 'BRK-B', 'UNH', 'JNJ'],
        'Mid Cap 🏭': ['ROKU', 'CRWD', 'NET', 'DDOG', 'ZM', 'PTON', 'SNAP', 'TWLO', 'OKTA', 'ZS'],
        'Small Cap 🏪': ['SPCE', 'PLTR', 'CLOV', 'AMC', 'GME', 'BB', 'NOK', 'SNDL']
    }
    
    # Category selection
    category = st.selectbox('📊 Select Market Cap Category', list(stock_categories.keys()))
    
    # Stock selection within category
    stock = st.selectbox('🎯 Choose Stock Symbol', stock_categories[category])
    
    # Manual input option
    st.markdown("---")
    manual_stock = st.text_input('✏️ Or enter custom symbol', '', placeholder='e.g., NFLX')
    if manual_stock:
        stock = manual_stock.upper()
    
    # Info panel
    st.markdown("""
    <div class="sidebar-info">
        <h4>🤖 AI Model Info</h4>
        <p>• Deep LSTM Neural Network</p>
        <p>• 4-Layer Architecture</p>
        <p>• 100-Day Historical Window</p>
        <p>• Dropout Regularization</p>
    </div>
    """, unsafe_allow_html=True)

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
    st.error(f"❌ Model not found for {stock}! Please train the model first.")
    st.stop()

# Download data
start = '2015-01-01'
end = '2024-12-31'

try:
    with st.spinner(f'📥 Loading data for {stock}...'):
        data = yf.download(stock, start, end)
        if data.empty:
            st.error(f"❌ No data found for {stock}")
            st.stop()
except Exception as e:
    st.error(f"❌ Error downloading data for {stock}: {e}")
    st.stop()

# Main content area
col1, col2 = st.columns([2, 1])

with col1:
    st.markdown(f"## 📊 {stock} Stock Analysis")
    
    # Key metrics in cards
    current_price = float(data.Close.iloc[-1])
    price_change = float(data.Close.iloc[-1] - data.Close.iloc[-2])
    pct_change = (price_change / float(data.Close.iloc[-2])) * 100
    volume = int(data.Volume.iloc[-1])
    
    # Metrics row
    metric_cols = st.columns(4)
    
    with metric_cols[0]:
        st.markdown(f"""
        <div class="metric-card">
            <h3>${current_price:.2f}</h3>
            <p>Current Price</p>
        </div>
        """, unsafe_allow_html=True)
    
    with metric_cols[1]:
        color = "🟢" if price_change >= 0 else "🔴"
        st.markdown(f"""
        <div class="metric-card">
            <h3>{color} ${price_change:.2f}</h3>
            <p>Daily Change</p>
        </div>
        """, unsafe_allow_html=True)
    
    with metric_cols[2]:
        st.markdown(f"""
        <div class="metric-card">
            <h3>{pct_change:.2f}%</h3>
            <p>% Change</p>
        </div>
        """, unsafe_allow_html=True)
    
    with metric_cols[3]:
        st.markdown(f"""
        <div class="metric-card">
            <h3>{volume:,.0f}</h3>
            <p>Volume</p>
        </div>
        """, unsafe_allow_html=True)

with col2:
    st.markdown("## 📈 Quick Stats")
    
    # Calculate additional metrics
    ma_50 = float(data.Close.rolling(50).mean().iloc[-1])
    ma_200 = float(data.Close.rolling(200).mean().iloc[-1])
    high_52w = float(data.Close.tail(252).max())
    low_52w = float(data.Close.tail(252).min())
    
    st.metric("50-Day MA", f"${ma_50:.2f}")
    st.metric("200-Day MA", f"${ma_200:.2f}")
    st.metric("52W High", f"${high_52w:.2f}")
    st.metric("52W Low", f"${low_52w:.2f}")

# Technical Analysis Charts
st.markdown("## 📈 Technical Analysis")

# Calculate moving averages
ma_50_days = data.Close.rolling(50).mean()
ma_100_days = data.Close.rolling(100).mean()
ma_200_days = data.Close.rolling(200).mean()

# Price vs Moving Averages Chart
st.subheader('📊 Price vs Moving Averages')
fig1 = plt.figure(figsize=(12,8))
plt.plot(data.index, data.Close, 'b-', label='Close Price', linewidth=2)
plt.plot(data.index, ma_50_days, 'r-', label='50-day MA', alpha=0.8)
plt.plot(data.index, ma_100_days, 'orange', label='100-day MA', alpha=0.8)
plt.plot(data.index, ma_200_days, 'purple', label='200-day MA', alpha=0.8)
plt.title(f'{stock} - Price vs Moving Averages')
plt.xlabel('Time')
plt.ylabel('Price ($)')
plt.legend()
plt.grid(True, alpha=0.3)
st.pyplot(fig1)

# Volume Chart
st.subheader('📈 Trading Volume')
fig2 = plt.figure(figsize=(12,4))
volume_data = data.Volume.values.flatten()
plt.plot(volume_data, color='blue', alpha=0.7)
plt.fill_between(range(len(volume_data)), volume_data, alpha=0.3, color='lightblue')
plt.title(f'{stock} - Trading Volume')
plt.xlabel('Time')
plt.ylabel('Volume')
plt.grid(True, alpha=0.3)
st.pyplot(fig2)

# Recent Price Action
st.subheader('🔍 Recent Price Action (Last 100 Days)')
recent_data = data.tail(100)
fig3 = plt.figure(figsize=(12,6))
plt.plot(recent_data.index, recent_data.Close, 'g-', linewidth=2, label='Close Price')
plt.plot(recent_data.index, recent_data.Close.rolling(20).mean(), 'r--', alpha=0.7, label='20-day MA')
plt.title(f'{stock} - Recent Price Action')
plt.xlabel('Time')
plt.ylabel('Price ($)')
plt.legend()
plt.grid(True, alpha=0.3)
st.pyplot(fig3)

# AI Predictions Section
st.markdown("## 🤖 AI Prediction Analysis")

# Prepare test data
data_train = pd.DataFrame(data.Close[0: int(len(data)*0.80)])
data_test = pd.DataFrame(data.Close[int(len(data)*0.80): len(data)])

pas_100_days = data_train.tail(100)
data_test = pd.concat([pas_100_days, data_test], ignore_index=True)
data_test_scale = scaler.transform(data_test)

x = []
y = []

for i in range(100, data_test_scale.shape[0]):
    x.append(data_test_scale[i-100:i])
    y.append(data_test_scale[i,0])

x, y = np.array(x), np.array(y)

predict = model.predict(x)

scale = 1/scaler.scale_
predict = predict * scale
y = y * scale

# Calculate accuracy metrics
mae = np.mean(np.abs(y - predict.flatten()))
rmse = np.sqrt(np.mean((y - predict.flatten())**2))
mape = np.mean(np.abs((y - predict.flatten()) / y)) * 100

# Performance metrics with styled cards
st.markdown("### 🎯 Model Performance")

perf_cols = st.columns(3)

with perf_cols[0]:
    st.markdown(f"""
    <div class="metric-card">
        <h3>${mae:.2f}</h3>
        <p>Mean Absolute Error</p>
    </div>
    """, unsafe_allow_html=True)

with perf_cols[1]:
    st.markdown(f"""
    <div class="metric-card">
        <h3>${rmse:.2f}</h3>
        <p>Root Mean Square Error</p>
    </div>
    """, unsafe_allow_html=True)

with perf_cols[2]:
    if mape < 5:
        accuracy_class = "accuracy-high"
        accuracy_text = "🎯 High Accuracy"
    elif mape < 10:
        accuracy_class = "accuracy-good"
        accuracy_text = "📊 Good Accuracy"
    else:
        accuracy_class = "accuracy-moderate"
        accuracy_text = "⚠️ Moderate Accuracy"
    
    st.markdown(f"""
    <div class="metric-card {accuracy_class}">
        <h3>{mape:.2f}%</h3>
        <p>{accuracy_text}</p>
    </div>
    """, unsafe_allow_html=True)

# Prediction vs Actual Chart
st.markdown("### 📊 Actual vs Predicted Prices")

pred_fig = go.Figure()

pred_fig.add_trace(go.Scatter(
    y=y, 
    mode='lines',
    name='Actual Price',
    line=dict(color='#2E8B57', width=3)
))

pred_fig.add_trace(go.Scatter(
    y=predict.flatten(), 
    mode='lines',
    name='Predicted Price',
    line=dict(color='#FF6347', width=3, dash='dash')
))

pred_fig.update_layout(
    title=f'{stock} - AI Prediction Accuracy',
    xaxis_title='Time Period',
    yaxis_title='Price ($)',
    height=500,
    template='plotly_white',
    showlegend=True
)

st.plotly_chart(pred_fig, use_container_width=True)

# Recent data table
st.markdown("### 📋 Recent Trading Data")
recent_data = data.tail(10).copy()
recent_data.index = recent_data.index.strftime('%Y-%m-%d')
st.dataframe(recent_data.style.format({
    'Open': '${:.2f}',
    'High': '${:.2f}',
    'Low': '${:.2f}',
    'Close': '${:.2f}',
    'Adj Close': '${:.2f}',
    'Volume': '{:,.0f}'
}), use_container_width=True)

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666; padding: 2rem;">
    <p>🤖 Powered by Deep Learning LSTM Neural Networks | 📊 Real-time Market Data via Yahoo Finance</p>
    <p>⚠️ This is for educational purposes only. Not financial advice.</p>
</div>
""", unsafe_allow_html=True)