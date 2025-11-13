import numpy as np
import pandas as pd
import yfinance as yf
from keras.models import load_model
import streamlit as st
import altair as alt  # <-- Import Altair
import pickle
import os
from datetime import datetime

# Page configuration (remains the same)
st.set_page_config(
    page_title="Stock Market AI Predictor",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="auto"
)

# --- NEW DARK THEME CSS ---
# This CSS block replaces your entire original <style> block
st.markdown("""
<style>
    /* Base theme */
    :root {
        --primary-color: #3E72F6; /* Blue from image */
        --green-color: #00C48F;    /* Green from image */
        --red-color: #F84A6F;        /* Red from image */
        --bg-color-main: #1A1C2C;   /* Main dark background */
        --bg-color-secondary: #25273C; /* Sidebar/Card background */
        --text-color-primary: #FAFAFA; /* Primary text (light) */
        --text-color-secondary: #A0AEC0; /* Secondary text (grey) */
        --border-color: #4A5568;  /* Border color */
    }

    /* Apply base background and text color */
    .main, [data-testid="stAppViewContainer"] {
        background-color: var(--bg-color-main);
        color: var(--text-color-primary);
    }

    /* --- Sidebar --- */
    [data-testid="stSidebar"] {
        background-color: var(--bg-color-secondary);
        border-right: 1px solid var(--border-color);
    }
    [data-testid="stSidebar"] * {
        color: var(--text-color-primary);
    }
    
    /* Company Logo Placeholder */
    [data-testid="stSidebar"]::before {
        content: "COMPANY LOGO"; /* Placeholder for your logo */
        display: block;
        font-size: 1.5rem;
        font-weight: 700;
        text-align: center;
        padding: 1.5rem 0;
        margin-bottom: 1rem;
        border-bottom: 1px solid var(--border-color);
    }

    /* --- Main Content --- */
    
    /* Headers */
    h1, h2, h3, h4, h5, h6 {
        color: var(--text-color-primary) !important;
    }
    
    /* Section Headers */
    .section-header {
        font-size: 1.75rem;
        font-weight: 600;
        color: var(--text-color-primary);
        margin: 1.5rem 0 1rem 0;
        padding-bottom: 0.5rem;
        border-bottom: 2px solid var(--primary-color);
    }

    /* --- Metric Cards --- */
    [data-testid="stMetric"] {
        background-color: var(--bg-color-secondary);
        border: 1px solid var(--border-color);
        border-radius: 8px;
        padding: 1.25rem;
        box-shadow: 0 4px 12px rgba(0,0,0,0.1);
        transition: all 0.2s ease;
    }
    [data-testid="stMetric"]:hover {
        border-color: var(--primary-color);
        box-shadow: 0 4px 20px rgba(0,0,0,0.2);
    }
    
    /* Metric Label (e.g., "Current Price") */
    [data-testid="stMetricLabel"] {
        font-size: 0.9rem;
        color: var(--text-color-secondary);
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    /* Metric Value (e.g., "$150.25") */
    [data-testid="stMetricValue"] {
        font-size: 2rem;
        font-weight: 700;
        color: var(--text-color-primary);
    }
    
    /* Metric Delta (e.g., "+1.2%") */
    [data-testid="stMetricDelta"] {
        font-size: 1rem;
        font-weight: 500;
    }
    /* Explicitly color deltas */
    div[data-testid="stMetricDelta"] > div[style*="color: rgb(255, 75, 75)"] {
        color: var(--red-color) !important;
    }
    div[data-testid="stMetricDelta"] > div[style*="color: rgb(34, 197, 94)"] {
        color: var(--green-color) !important;
    }

    /* --- Other Widgets --- */
    [data-testid="stSelectbox"] {
        border-radius: 8px;
    }
    
    [data-testid="stDataFrame"] {
        background-color: var(--bg-color-secondary);
        border: 1px solid var(--border-color);
        border-radius: 8px;
    }
    [data-testid="stDataFrame"] * {
        color: var(--text-color-primary);
    }
    .dataframe th {
        background-color: #32354A; /* Darker header for table */
        color: var(--text-color-primary);
        font-weight: 600;
    }
    .dataframe td {
        border-bottom: 1px solid var(--border-color);
    }
    
    /* Hide Streamlit elements */
    footer {visibility: hidden;}
    [data-testid="stHeader"] {visibility: hidden;}
    
</style>
""", unsafe_allow_html=True)


# --- Sidebar ---
# (Your sidebar logic is good, no changes needed)
with st.sidebar:
    st.markdown("### 🎯 Stock Selection")
    
    market_status = "🟢 Market Open" if 9 <= datetime.now().hour <= 16 else "🔴 Market Closed"
    st.markdown(f"**{market_status}**")
    
    stock_categories = {
        '🏢 Large Cap': ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA', 'META', 'NVDA', 'BRK-B', 'UNH', 'JNJ'],
        '🏠 Mid Cap': ['ROKU', 'CRWD', 'NET', 'DDOG', 'ZM', 'PTON', 'SNAP', 'TWLO', 'OKTA', 'ZS'],
        '🏡 Small Cap': ['SPCE', 'PLTR', 'CLOV', 'AMC', 'GME', 'BB', 'NOK', 'SNDL']
    }
    
    category = st.selectbox('Market Cap Category', list(stock_categories.keys()))
    stock = st.selectbox('Stock Symbol', stock_categories[category])
    
    st.markdown("---")
    st.markdown("✏️ **Custom Stock**")
    manual_stock = st.text_input('Enter Symbol', '', placeholder='e.g., NFLX, TSLA')
    if manual_stock:
        stock = manual_stock.upper()
    
    st.markdown("---")
    st.markdown("### 🤖 AI Model Architecture")
    st.info(
        "🧠 Deep LSTM Neural Network\n\n"
        "🏗️ 4-Layer Architecture\n\n"
        "📅 100-Day Historical Window\n\n"
        "🚫 Dropout Regularization"
    )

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

# Load model
model, scaler = load_stock_model(stock)
if model is None:
    st.error(f"Model not found for {stock}! Please train the model first.")
    st.stop()

# Download data
start = '2015-01-01'
end = datetime.now().strftime('%Y-%m-%d') # Use today as end date

try:
    with st.spinner(f'Loading data for {stock}...'):
        data = yf.download(stock, start, end)
        if data.empty:
            st.error(f"No data found for {stock}")
            st.stop()
except Exception as e:
    st.error(f"Error downloading data for {stock}: {e}")
    st.stop()

# --- Main Content ---

st.markdown(f'<div class="section-header">{stock} Market Dashboard</div>', unsafe_allow_html=True)

# Key metrics
current_price = data.Close.iloc[-1]
price_change = data.Close.iloc[-1] - data.Close.iloc[-2]
pct_change = (price_change / data.Close.iloc[-2]) * 100
volume = data.Volume.iloc[-1]
ma_50 = data.Close.rolling(50).mean().iloc[-1]
ma_200 = data.Close.rolling(200).mean().iloc[-1]
high_52w = data.Close.tail(252).max()
low_52w = data.Close.tail(252).min()

# --- Re-structured Layout (similar to image) ---
# We use st.columns to create a main content area and a right-hand metric bar
col1, col2 = st.columns([3, 1])

with col2:
    st.markdown("#### Key Metrics")
    
    # --- REPLACED HTML WITH st.metric ---
    st.metric("Current Price", f"${current_price:.2f}")
    st.metric("Daily Change", f"${price_change:.2f}", f"{pct_change:.2f}%")
    st.metric("Trading Volume", f"{volume:,.0f}")
    st.metric("52W High", f"${high_52w:.2f}")
    st.metric("52W Low", f"${low_52w:.2f}")
    st.metric("50-Day MA", f"${ma_50:.2f}")
    st.metric("200-Day MA", f"${ma_200:.2f}")
    
    
with col1:
    # --- AI Predictions ---
    # (Your prediction logic is good, no changes needed)
    data_train = pd.DataFrame(data.Close[0: int(len(data)*0.80)])
    data_test = pd.DataFrame(data.Close[int(len(data)*0.80): len(data)])

    pas_100_days = data_train.tail(100)
    data_test_df = pd.concat([pas_100_days, data_test], ignore_index=True)
    data_test_scale = scaler.transform(data_test_df)

    x = []
    y = []

    for i in range(100, data_test_scale.shape[0]):
        x.append(data_test_scale[i-100:i])
        y.append(data_test_scale[i,0])

    x, y = np.array(x), np.array(y)
    predict = model.predict(x)
    
    scale = 1/scaler.scale_[0]
    predict = predict * scale
    y = y * scale

    # --- REPLACED MATPLOTLIB WITH ALTAIR ---
    st.markdown("#### AI Prediction vs. Actual Price")
    
    # Create prediction DataFrame
    pred_df = pd.DataFrame({
        'Time Period': range(len(y)),
        'Actual Price': y,
        'Predicted Price': predict.flatten()
    })
    
    # Melt for Altair
    pred_df_melted = pred_df.melt('Time Period', var_name='Price Type', value_name='Price')
    
    # Create Altair chart
    chart_pred = alt.Chart(pred_df_melted).mark_line(opacity=0.8).encode(
        x=alt.X('Time Period', axis=alt.Axis(title='Time Period', grid=False)),
        y=alt.Y('Price', axis=alt.Axis(title='Price ($)', format='$,.2f')),
        color=alt.Color('Price Type', 
            legend=alt.Legend(title="Price Type"),
            scale=alt.Scale(domain=['Actual Price', 'Predicted Price'], range=[str(var_green_color), str(var_primary_color)])
        ),
        tooltip=['Time Period', 'Price Type', alt.Tooltip('Price', format='$,.2f')]
    ).properties(
        # Title is in st.markdown
    ).interactive()
    
    st.altair_chart(chart_pred, use_container_width=True)

    # Calculate accuracy metrics
    mae = np.mean(np.abs(y - predict.flatten()))
    rmse = np.sqrt(np.mean((y - predict.flatten())**2))
    mape = np.mean(np.abs((y - predict.flatten()) / y)) * 100
    
    st.markdown("#### Model Performance")
    c1, c2, c3 = st.columns(3)
    c1.metric("Mean Absolute Error", f"${mae:.2f}")
    c2.metric("Root Mean Square Error", f"${rmse:.2f}")
    c3.metric("Mean Abs. % Error", f"{mape:.2f}%")


    # --- REPLACED MATPLOTLIB WITH ALTAIR ---
    st.markdown("#### Price vs. Moving Averages")
    
    # Prepare data for MA chart
    ma_50_days = data.Close.rolling(50).mean().rename('50-day MA')
    ma_100_days = data.Close.rolling(100).mean().rename('100-day MA')
    ma_200_days = data.Close.rolling(200).mean().rename('200-day MA')
    
    ma_data = pd.concat([data.Close, ma_50_days, ma_100_days, ma_200_days], axis=1).reset_index()
    ma_data_melted = ma_data.melt('Date', var_name='Metric', value_name='Price')
    
    # Create Altair chart
    chart_ma = alt.Chart(ma_data_melted).mark_line(opacity=0.8).encode(
        x=alt.X('Date', axis=alt.Axis(title='Date', grid=False)),
        y=alt.Y('Price', axis=alt.Axis(title='Price ($)', format='$,.2f')),
        color=alt.Color('Metric', legend=alt.Legend(title="Metric")),
        tooltip=['Date', 'Metric', alt.Tooltip('Price', format='$,.2f')]
    ).properties(
        # Title is in st.markdown
    ).interactive()
    
    st.altair_chart(chart_ma, use_container_width=True)
    
    
    # --- REPLACED MATPLOTLIB WITH ALTAIR ---
    st.markdown("#### Trading Volume")
    
    # Prepare data for Volume chart
    volume_data = data.reset_index()[['Date', 'Volume']]
    
    chart_volume = alt.Chart(volume_data).mark_area(
        line={'color': var_primary_color},
        color=alt.Gradient(
            gradient='linear',
            stops=[alt.GradientStop(color='rgba(62, 114, 246, 0.5)', offset=0),
                   alt.GradientStop(color='rgba(62, 114, 246, 0)', offset=1)],
            x1=1, x2=1, y1=1, y2=0
        )
    ).encode(
        x=alt.X('Date', axis=alt.Axis(title='Date', grid=False)),
        y=alt.Y('Volume', axis=alt.Axis(title='Volume')),
        tooltip=['Date', 'Volume']
    ).properties(
        # Title is in st.markdown
    ).interactive()

    st.altair_chart(chart_volume, use_container_width=True)

    # --- Recent data table ---
    st.markdown("#### Recent Trading Data")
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