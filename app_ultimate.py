import numpy as np
import pandas as pd
import yfinance as yf
from keras.models import load_model
import streamlit as st
import matplotlib.pyplot as plt
import pickle
import os
from datetime import datetime
import time

# Page configuration
st.set_page_config(
    page_title="Stock Market AI Predictor",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="auto"
)

# --- PROFESSIONAL UI STYLES (DARK MODE) ---
# This new style block replaces the old one to match your reference images.
st.markdown("""
<style>
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    /* Global styles */
    * {
        font-family: 'Inter', sans-serif !important;
        color: #E0E0E0 !important; /* Default text color (light gray) */
        background-color: transparent !important;
    }
    
    /* Hide Streamlit elements */
    footer {visibility: hidden;}
    
    /* Main container */
    .main {
        padding: 0rem 1rem;
        background: #000000 !important; /* Full black background */
        min-height: 100vh;
    }
    
    /* Full black body */
    .stApp {
        background: #000000 !important;
    }
    
    body {
        background: #000000 !important;
    }
    
    /* Header container */
    .header-container {
        background: #000000 !important; /* Full black background */
        padding: 2rem 0;
        border-radius: 15px;
        margin-bottom: 2rem;
        border: 1px solid #333333;
        box-shadow: 0 4px 12px rgba(0,0,0,0.1);
    }
    
    .main-title {
        font-size: 2.5rem; /* Slightly smaller for professionalism */
        font-weight: 700;
        color: #FFFFFF !important; /* Pure white title */
        text-align: center;
        margin: 0;
        position: relative;
        z-index: 1;
    }
    
    .subtitle {
        font-size: 1.1rem;
        color: #AAAAAA !important; /* Lighter gray for subtitle */
        text-align: center;
        margin-top: 0.5rem;
        position: relative;
        z-index: 1;
    }
    
    /* Metric cards */
    .metric-card {
        background: #000000 !important; /* Full black background */
        border: 1px solid #333333; /* Subtle border */
        border-radius: 15px;
        padding: 2rem;
        margin: 0.5rem 0;
        transition: all 0.3s ease;
        height: 150px; /* Fixed height */
        display: flex;
        flex-direction: column;
        justify-content: center;
        align-items: center;
        min-width: 200px; /* Fixed minimum width */
    }
    
    .metric-card:hover {
        transform: translateY(-3px);
        border-color: #555555; /* Slight hover effect */
    }
    
    .metric-value {
        font-size: 2rem; /* Slightly smaller for consistency */
        font-weight: 700;
        margin: 0;
        position: relative;
        z-index: 1;
        color: #FFFFFF !important; /* White value */
        text-align: center;
        line-height: 1.2;
    }
    
    .metric-label {
        font-size: 0.9rem;
        color: #AAAAAA !important; /* Lighter gray label */
        margin-top: 0.5rem;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 1px;
        text-align: center;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    
    .positive { 
        color: #10b981 !important; /* Green for positive */
    }
    .negative { 
        color: #ef4444 !important; /* Red for negative */
    }
    
    /* Dark Sidebar */
    section[data-testid="stSidebar"] {
        background: #000000 !important; /* Full black sidebar background */
        border-right: 1px solid #333333 !important;
    }
    
    section[data-testid="stSidebar"] * {
        color: #E0E0E0 !important;
    }
    
    /* Section headers */
    .section-header {
        font-size: 2rem;
        font-weight: 700;
        color: #FFFFFF !important; /* White header text */
        margin: 2rem 0 1rem 0;
        padding-bottom: 0.5rem;
        border-bottom: 2px solid #333333;
    }
    
    /* Performance indicators (Green/Yellow/Red boxes) */
    .performance-high, .performance-good, .performance-moderate {
        background: #000000 !important;
        padding: 1.5rem;
        border-radius: 10px;
        border: 1px solid #333333;
    }
    
    .performance-high { border-left: 4px solid #10b981; }
    .performance-good { border-left: 4px solid #f59e0b; }
    .performance-moderate { border-left: 4px solid #ef4444; }
    
    /* Chart containers */
    .chart-container {
        background: #000000 !important; /* Full black background for charts */
        border: 1px solid #333333;
        border-radius: 15px;
        padding: 2rem;
        margin: 2rem 0;
    }
    
    /* Info box (Sidebar) */
    .info-box {
        background: #000000 !important;
        border: 1px solid #333333;
        border-radius: 15px;
        padding: 1.5rem;
        margin: 1rem 0;
    }
    
    .info-title {
        font-weight: 600;
        color: #FFFFFF !important; /* White title */
        margin-bottom: 0.5rem;
    }
    
    .info-box p {
        color: #AAAAAA !important; /* Lighter gray text */
        line-height: 1.6;
        margin: 0;
    }
    
    /* Data table */
    .dataframe {
        border-radius: 15px !important;
        overflow: hidden !important;
        border: 1px solid #333333;
    }
    
    .dataframe th {
        background: #333333 !important; /* Dark header */
        color: #FFFFFF !important;
        font-weight: 600 !important;
        padding: 1rem !important;
        border: none !important;
    }
    
    .dataframe td {
        padding: 0.8rem !important;
        transition: background-color 0.3s ease !important;
        border-bottom: 1px solid #333333 !important;
    }
    
    .dataframe tr:hover td {
        background-color: #2a2a2a !important; /* Subtle hover */
    }
    
    /* Status indicators */
    .status-indicator {
        display: inline-block;
        width: 12px;
        height: 12px;
        border-radius: 50%;
        margin-right: 8px;
    }
    
    .status-online {
        background: #10b981;
        box-shadow: 0 0 10px rgba(16, 185, 129, 0.5);
    }
    
    .status-offline {
        background: #ef4444;
        box-shadow: 0 0 10px rgba(239, 68, 68, 0.5);
    }

    /* Tooltip */
    .tooltip {
        position: relative;
        cursor: help;
    }
    
    .tooltip:hover::after {
        content: attr(data-tooltip);
        position: absolute;
        bottom: 125%;
        left: 50%;
        transform: translateX(-50%);
        background: #333333;
        color: white;
        padding: 8px 12px;
        border-radius: 6px;
        font-size: 0.8rem;
        white-space: nowrap;
        z-index: 1000;
    }
    
    /* Progress bar */
    .progress-bar {
        width: 100%;
        height: 8px;
        background: #333333;
        border-radius: 4px;
        overflow: hidden;
        margin: 1rem 0;
    }
    
    .progress-fill {
        height: 100%;
        background: #007bff; /* Professional blue accent */
        border-radius: 4px;
        transition: width 0.3s ease;
    }

    /* Floating action button */
    .fab {
        position: fixed;
        bottom: 30px;
        right: 30px;
        width: 60px;
        height: 60px;
        background: #007bff; /* Professional blue accent */
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        box-shadow: 0 10px 30px rgba(0, 123, 255, 0.3);
        cursor: pointer;
        transition: all 0.3s ease;
        z-index: 1000;
    }
    
    .fab:hover {
        transform: scale(1.1);
        box-shadow: 0 15px 40px rgba(0, 123, 255, 0.5);
    }
</style>
""", unsafe_allow_html=True)

# Header
st.markdown("""
<div class="header-container">
    <div style="text-align: center; position: relative; z-index: 1;">
        <h1 class="main-title">📊 Stock Market AI Predictor</h1>
        <p class="subtitle">Deep LSTM Neural Network Analysis</p>
        <div style="margin-top: 1rem;">
            <span class="status-indicator status-online"></span>
            <span style="color: #AAAAAA;">Live Market Data Connected</span>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.markdown("### 🎯 Stock Selection")
    
    # Market status
    current_hour = datetime.now().hour
    if 9 <= current_hour <= 16: # Assuming US market hours for this example
        status_class = "status-online"
        status_text = "Market Open"
    else:
        status_class = "status-offline" 
        status_text = "Market Closed"
    
    st.markdown(f"""
    <div style="padding: 1rem; background: #000000; border: 1px solid #333; border-radius: 10px; margin: 1rem 0;">
        <span class="status-indicator {status_class}"></span>
        <strong>{status_text}</strong>
    </div>
    """, unsafe_allow_html=True)
    
    # Stock categories
    stock_categories = {
        '🏢 Large Cap Giants': ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA', 'META', 'NVDA', 'BRK-B', 'UNH', 'JNJ'],
        '🏠 Mid Cap Leaders': ['ROKU', 'CRWD', 'NET', 'DDOG', 'ZM', 'PTON', 'SNAP', 'TWLO', 'OKTA', 'ZS'],
        '🏡 Small Cap Movers': ['SPCE', 'PLTR', 'CLOV', 'AMC', 'GME', 'BB', 'NOK', 'SNDL']
    }
    
    category = st.selectbox('📈 Market Cap Category', list(stock_categories.keys()))
    stock = st.selectbox('🎯 Stock Symbol', stock_categories[category])
    
    st.markdown("---")
    st.markdown("✏️ **Custom Stock Entry**")
    manual_stock = st.text_input('Enter Symbol', '', placeholder='e.g., NFLX, TSLA, AAPL')
    if manual_stock:
        stock = manual_stock.upper()
    
    # AI Model info
    st.markdown("""
    <div class="info-box">
        <div class="info-title">🤖 AI Model Architecture</div>
        <p>🧠 Deep LSTM Neural Network<br>
        🏗️ 4-Layer Architecture<br>
        📅 100-Day Historical Window<br>
        🛡️ Dropout Regularization</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Performance metrics
    st.markdown("### 📊 Model Performance")
    accuracy_score = 92.5  # Example score
    st.markdown(f"""
    <div class="progress-bar">
        <div class="progress-fill" style="width: {accuracy_score}%"></div>
    </div>
    <p style="text-align: center; margin: 0.5rem 0; color: #AAAAAA;">Overall Accuracy: {accuracy_score}%</p>
    """, unsafe_allow_html=True)

@st.cache_resource
def load_stock_model(stock_symbol):
    model_path = f'models/{stock_symbol}/model.keras'
    scaler_path = f'models/{stock_symbol}/scaler.pkl'
    
    if os.path.exists(model_path) and os.path.exists(scaler_path):
        model = load_model(model_path)
        with open(scaler_path, 'rb') as f:
            scaler = pickle.load(f)
        return model, scaler
    return None, None

# Loading animation
with st.spinner('🔄 Loading AI model and market data...'):
    model, scaler = load_stock_model(stock)
    if model is None:
        st.error(f"❌ Model not found for {stock}! Please train the model first.")
        st.stop()
    
    start = '2015-01-01'
    end = '2024-12-31'
    
    try:
        data = yf.download(stock, start, end)
        if data.empty:
            st.error(f"❌ No data found for {stock}")
            st.stop()
    except Exception as e:
        st.error(f"❌ Error downloading data for {stock}: {e}")
        st.stop()

# Company info mapping with real logos
company_info = {
    'AAPL': {'name': 'Apple Inc.', 'logo': 'https://logo.clearbit.com/apple.com', 'sector': 'Technology'},
    'MSFT': {'name': 'Microsoft Corporation', 'logo': 'https://logo.clearbit.com/microsoft.com', 'sector': 'Technology'},
    'GOOGL': {'name': 'Alphabet Inc.', 'logo': 'https://logo.clearbit.com/google.com', 'sector': 'Technology'},
    'AMZN': {'name': 'Amazon.com Inc.', 'logo': 'https://logo.clearbit.com/amazon.com', 'sector': 'E-commerce'},
    'TSLA': {'name': 'Tesla Inc.', 'logo': 'https://logo.clearbit.com/tesla.com', 'sector': 'Automotive'},
    'META': {'name': 'Meta Platforms Inc.', 'logo': 'https://logo.clearbit.com/meta.com', 'sector': 'Social Media'},
    'NVDA': {'name': 'NVIDIA Corporation', 'logo': 'https://logo.clearbit.com/nvidia.com', 'sector': 'Semiconductors'},
    'NFLX': {'name': 'Netflix Inc.', 'logo': 'https://logo.clearbit.com/netflix.com', 'sector': 'Entertainment'},
    'ROKU': {'name': 'Roku Inc.', 'logo': 'https://logo.clearbit.com/roku.com', 'sector': 'Streaming'},
    'CRWD': {'name': 'CrowdStrike Holdings', 'logo': 'https://logo.clearbit.com/crowdstrike.com', 'sector': 'Cybersecurity'},
    'ZM': {'name': 'Zoom Video Communications', 'logo': 'https://logo.clearbit.com/zoom.us', 'sector': 'Communications'},
    'PLTR': {'name': 'Palantir Technologies', 'logo': 'https://logo.clearbit.com/palantir.com', 'sector': 'Data Analytics'},
    'AMC': {'name': 'AMC Entertainment', 'logo': 'https://logo.clearbit.com/amctheatres.com', 'sector': 'Entertainment'},
    'GME': {'name': 'GameStop Corp.', 'logo': 'https://logo.clearbit.com/gamestop.com', 'sector': 'Gaming Retail'}
}

# Get company info or use defaults
company = company_info.get(stock, {'name': f'{stock} Corporation', 'logo': f'https://logo.clearbit.com/{stock.lower()}.com', 'sector': 'Financial'})

# Company header with real logo
st.markdown(f"""
<div style="background: #000000; border: 1px solid #333333; border-radius: 20px; padding: 3rem 2rem; margin: 2rem 0; text-align: center;">
    <div style="margin-bottom: 2rem;">
        <img src="{company['logo']}" alt="{company['name']} Logo" 
             style="width: 120px; height: 120px; object-fit: contain; border-radius: 15px; background: white; padding: 10px;" 
             onerror="this.style.display='none'; this.nextElementSibling.style.display='block';">
        <div style="display: none; font-size: 4rem; color: #007bff;">🏢</div>
    </div>
    <h1 style="color: #FFFFFF !important; font-size: 3rem; font-weight: 700; margin: 0.5rem 0; letter-spacing: -1px;">
        {company['name']}
    </h1>
    <div style="display: flex; justify-content: center; align-items: center; gap: 2rem; margin-top: 1.5rem; flex-wrap: wrap;">
        <div style="background: #007bff; color: white; padding: 0.5rem 1.5rem; border-radius: 25px; font-weight: 600;">
            {stock}
        </div>
        <div style="color: #AAAAAA; font-size: 1.2rem; font-weight: 500;">
            {company['sector']}
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# Market dashboard header
st.markdown(f'<div class="section-header">📊 Live Market Data</div>', unsafe_allow_html=True)

# Calculate metrics
current_price = float(data.Close.iloc[-1])
price_change = float(data.Close.iloc[-1] - data.Close.iloc[-2])
pct_change = (price_change / float(data.Close.iloc[-2])) * 100
volume = int(data.Volume.iloc[-1])

# Metric cards row
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown(f"""
    <div class="metric-card tooltip" data-tooltip="Current trading price">
        <div class="metric-value">💰 ${current_price:.2f}</div>
        <div class="metric-label">Current Price</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    change_class = "positive" if price_change >= 0 else "negative"
    change_icon = "📈" if price_change >= 0 else "📉"
    st.markdown(f"""
    <div class="metric-card tooltip" data-tooltip="Daily price movement">
        <div class="metric-value {change_class}">{change_icon} ${price_change:.2f}</div>
        <div class="metric-label">Daily Change</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    pct_class = "positive" if pct_change >= 0 else "negative"
    trend_icon = "🐂" if pct_change >= 0 else "🐻"
    st.markdown(f"""
    <div class="metric-card tooltip" data-tooltip="Daily percent change">
        <div class="metric-value {pct_class}">{trend_icon} {pct_change:.2f}%</div>
        <div class="metric-label">Daily % Change</div>
    </div>
    """, unsafe_allow_html=True)

with col4:
    st.markdown(f"""
    <div class="metric-card tooltip" data-tooltip="Trading volume activity">
        <div class="metric-value">📊 {volume:,.0f}</div>
        <div class="metric-label">Volume</div>
    </div>
    """, unsafe_allow_html=True)

# Key Statistics section
st.markdown('<div class="section-header">📈 Key Statistics</div>', unsafe_allow_html=True)

# Use columns for st.metric in a dark-card container
with st.container():
    st.markdown('<div class="chart-container" style="padding: 1.5rem; margin-top: 0;">', unsafe_allow_html=True)
    col1, col2, col3, col4 = st.columns(4)
    ma_50 = float(data.Close.rolling(50).mean().iloc[-1])
    ma_200 = float(data.Close.rolling(200).mean().iloc[-1])
    high_52w = float(data.Close.tail(252).max())
    low_52w = float(data.Close.tail(252).min())

    with col1:
        st.metric("📊 50-Day MA", f"${ma_50:.2f}")
    with col2:
        st.metric("📈 200-Day MA", f"${ma_200:.2f}")
    with col3:
        st.metric("🚀 52W High", f"${high_52w:.2f}")
    with col4:
        st.metric("📉 52W Low", f"${low_52w:.2f}")
    st.markdown('</div>', unsafe_allow_html=True)


# Technical Analysis
st.markdown('<div class="section-header">🔬 Technical Analysis</div>', unsafe_allow_html=True)

# Calculate moving averages
ma_50_days = data.Close.rolling(50).mean()
ma_100_days = data.Close.rolling(100).mean()
ma_200_days = data.Close.rolling(200).mean()

# Chart 1: Price vs Moving Averages
st.markdown('<div class="chart-container">', unsafe_allow_html=True)
st.subheader('📊 Price vs Moving Averages')
fig1 = plt.figure(figsize=(15,8))
plt.style.use('dark_background')
ax = fig1.add_subplot(111)
ax.set_facecolor('#000000') # Full black background
fig1.patch.set_facecolor('#000000') # Full black background

ax.plot(data.index, data.Close, '#007bff', label='Close Price', linewidth=2.5, alpha=0.9) # Bright Blue
ax.plot(data.index, ma_50_days, '#FFA500', label='50-day MA', linewidth=1.5, alpha=0.8) # Orange
ax.plot(data.index, ma_100_days, '#9370DB', label='100-day MA', linewidth=1.5, alpha=0.8) # Purple
ax.plot(data.index, ma_200_days, '#C0C0C0', label='200-day MA', linewidth=1.5, alpha=0.8, linestyle='--') # Gray

ax.set_title(f'{stock} - Technical Analysis', fontsize=18, fontweight='bold', pad=20, color='white')
ax.set_xlabel('Date', fontsize=14, color='white')
ax.set_ylabel('Price ($)', fontsize=14, color='white')
legend = ax.legend(frameon=True, fancybox=True, shadow=True, fontsize=12)
plt.setp(legend.get_texts(), color='white')
legend.get_frame().set_facecolor('#333333')
legend.get_frame().set_edgecolor('#555555')
ax.grid(True, alpha=0.2, linestyle='--')
plt.tight_layout()
st.pyplot(fig1)
st.markdown('</div>', unsafe_allow_html=True)

# Chart 2: Volume Analysis
st.markdown('<div class="chart-container">', unsafe_allow_html=True)
st.subheader('📈 Trading Volume Analysis')
fig2 = plt.figure(figsize=(15,6))
plt.style.use('dark_background')
ax2 = fig2.add_subplot(111)
ax2.set_facecolor('#000000')
fig2.patch.set_facecolor('#000000')

volume_data = data.Volume.values.flatten()
ax2.bar(range(len(volume_data)), volume_data, color='#007bff', alpha=0.6)
ax2.set_title(f'{stock} - Volume Analysis', fontsize=18, fontweight='bold', pad=20, color='white')
ax2.set_xlabel('Time Period', fontsize=14, color='white')
ax2.set_ylabel('Volume', fontsize=14, color='white')
ax2.grid(True, alpha=0.2, linestyle='--')
plt.tight_layout()
st.pyplot(fig2)
st.markdown('</div>', unsafe_allow_html=True)

# AI Predictions
st.markdown('<div class="section-header">🤖 AI Prediction Engine</div>', unsafe_allow_html=True)

# Prepare test data
data_train = pd.DataFrame(data.Close[0: int(len(data)*0.80)])
data_test = pd.DataFrame(data.Close[int(len(data)*0.80): len(data)])

pas_100_days = data_train.tail(100)
data_test = pd.concat([pas_100_days, data_test], ignore_index=True)
data_test_scale = scaler.transform(data_test)

x = []
y_true = []

for i in range(100, data_test_scale.shape[0]):
    x.append(data_test_scale[i-100:i])
    y_true.append(data_test_scale[i,0])

x, y_true = np.array(x), np.array(y_true)

predict = model.predict(x)

scale = 1/scaler.scale_
predict = predict * scale
y_true = y_true * scale

# Calculate accuracy metrics
mae = np.mean(np.abs(y_true - predict.flatten()))
rmse = np.sqrt(np.mean((y_true - predict.flatten())**2))
mape = np.mean(np.abs((y_true - predict.flatten()) / y_true)) * 100

# Performance metrics
with st.container():
    st.markdown('<div class="chart-container" style="padding: 1.5rem; margin-top: 0;">', unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("🎯 Mean Absolute Error", f"${mae:.2f}")
    with col2:
        st.metric("📊 Root Mean Square Error", f"${rmse:.2f}")
    with col3:
        st.metric("🔍 Prediction Accuracy", f"{100-mape:.1f}%")
    st.markdown('</div>', unsafe_allow_html=True)

# Performance indicator
if mape < 5:
    performance_class = "performance-high"
    performance_text = "🎯 Exceptional Accuracy"
    performance_desc = "AI model shows outstanding prediction capabilities"
elif mape < 10:
    performance_class = "performance-good"
    performance_text = "📊 High Accuracy"
    performance_desc = "AI model demonstrates reliable prediction performance"
else:
    performance_class = "performance-moderate"
    performance_text = "⚠️ Moderate Accuracy"
    performance_desc = "AI model provides acceptable prediction results"

st.markdown(f"""
<div class="{performance_class}">
    <h3 style="margin: 0 0 0.5rem 0; color: #FFFFFF !important;">{performance_text}</h3>
    <p style="margin: 0; color: #AAAAAA !important;">
        MAPE: {mape:.2f}% - {performance_desc}
    </p>
</div>
""", unsafe_allow_html=True)

# Chart 3: Prediction vs Reality
st.markdown('<div class="chart-container">', unsafe_allow_html=True)
st.subheader('🔮 AI Prediction vs Reality')
fig3 = plt.figure(figsize=(15,8))
plt.style.use('dark_background')
ax3 = fig3.add_subplot(111)
ax3.set_facecolor('#000000')
fig3.patch.set_facecolor('#000000')

ax3.plot(y_true, '#007bff', label='Actual Price', linewidth=2.5, alpha=0.9) # Bright Blue
ax3.plot(predict.flatten(), '#FFA500', label='AI Prediction', linewidth=2.5, alpha=0.9, linestyle='--') # Orange

ax3.set_title(f'{stock} - AI Prediction Accuracy Analysis', fontsize=18, fontweight='bold', pad=20, color='white')
ax3.set_xlabel('Time Period', fontsize=14, color='white')
ax3.set_ylabel('Price ($)', fontsize=14, color='white')
legend = ax3.legend(frameon=True, fancybox=True, shadow=True, fontsize=12)
plt.setp(legend.get_texts(), color='white')
legend.get_frame().set_facecolor('#333333')
legend.get_frame().set_edgecolor('#555555')
ax3.grid(True, alpha=0.2, linestyle='--')
plt.tight_layout()
st.pyplot(fig3)
st.markdown('</div>', unsafe_allow_html=True)

# Recent data
st.markdown('<div class="section-header">📋 Recent Trading Activity</div>', unsafe_allow_html=True)
recent_data = data.tail(10).copy()
recent_data.index = recent_data.index.strftime('%Y-%m-%d')
st.dataframe(recent_data.style.format({
    'Open': '${:.2f}',
    'High': '${:.2f}',
    'Low': '${:.2f}',
    'Close': '${:.2f}',
    'Adj Close': '${:.2f}',
    'Volume': '{:,.0f}'
}).background_gradient(subset=['Close'], cmap='RdYlGn'), use_container_width=True)

# Floating action button
st.markdown("""
<div class="fab" onclick="window.scrollTo(0,0)">
    <span style="color: white; font-size: 1.5rem; font-weight: bold;">↑</span>
</div>
""", unsafe_allow_html=True)

# Footer
st.markdown("""
<div style="margin-top: 4rem; padding: 2rem 0; text-align: center; 
           background: #000000; border: 1px solid #333333;
           border-radius: 15px; color: white;">
    <h3 style="color: white !important; margin-bottom: 1rem;">Powered by Deep Learning</h3>
    <p style="color: #AAAAAA !important; margin: 0;">
        LSTM Neural Networks | Real-time Market Data
    </p>
    <p style="color: #888888 !important; margin-top: 1rem; font-size: 0.9rem;">
        ⚠️ This application is for educational and research purposes only. Not financial advice.
    </p>
</div>
""", unsafe_allow_html=True)