import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from keras.layers import Dense, Dropout, LSTM
from keras.models import Sequential
import os
import pickle

# Stock categories
stock_categories = {
    'Large Cap': ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA', 'META', 'NVDA', 'BRK-B', 'UNH', 'JNJ'],
    'Mid Cap': ['ROKU', 'CRWD', 'NET', 'DDOG', 'ZM', 'PTON', 'SNAP', 'TWLO', 'OKTA', 'ZS'],
    'Small Cap': ['SPCE', 'PLTR', 'CLOV', 'AMC', 'GME', 'BB', 'NOK', 'SNDL']
}

def train_stock_model(stock_symbol):
    """Train LSTM model for a specific stock"""
    print(f"\n=== Training model for {stock_symbol} ===")
    
    # Download data
    start = '2015-01-01'
    end = '2024-12-31'
    
    try:
        data = yf.download(stock_symbol, start, end)
        if data.empty:
            print(f"No data found for {stock_symbol}")
            return False
            
        data.reset_index(inplace=True)
        data.dropna(inplace=True)
        
        if len(data) < 500:  # Need enough data
            print(f"Insufficient data for {stock_symbol}")
            return False
            
    except Exception as e:
        print(f"Error downloading data for {stock_symbol}: {e}")
        return False
    
    # Prepare data
    data_train = pd.DataFrame(data.Close[0: int(len(data)*0.80)])
    scaler = MinMaxScaler(feature_range=(0,1))
    data_train_scale = scaler.fit_transform(data_train)
    
    # Create sequences
    x, y = [], []
    for i in range(100, data_train_scale.shape[0]):
        x.append(data_train_scale[i-100:i])
        y.append(data_train_scale[i,0])
    
    x, y = np.array(x), np.array(y)
    
    if len(x) < 50:  # Need minimum sequences
        print(f"Insufficient sequences for {stock_symbol}")
        return False
    
    # Build model
    model = Sequential([
        LSTM(50, activation='relu', return_sequences=True, input_shape=(x.shape[1],1)),
        Dropout(0.2),
        LSTM(60, activation='relu', return_sequences=True),
        Dropout(0.3),
        LSTM(80, activation='relu', return_sequences=True),
        Dropout(0.4),
        LSTM(120, activation='relu'),
        Dropout(0.5),
        Dense(1)
    ])
    
    model.compile(optimizer='adam', loss='mean_squared_error')
    
    # Train with fewer epochs for multiple stocks
    model.fit(x, y, epochs=20, batch_size=32, verbose=0)
    
    # Save model and scaler
    model_dir = f'models/{stock_symbol}'
    os.makedirs(model_dir, exist_ok=True)
    
    model.save(f'{model_dir}/model.keras')
    with open(f'{model_dir}/scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    
    print(f"✓ Model saved for {stock_symbol}")
    return True

def main():
    """Train models for selected stocks"""
    print("Training Stock Market Prediction Models")
    print("=" * 40)
    
    # Create main models directory
    os.makedirs('models', exist_ok=True)
    
    successful_trains = 0
    total_stocks = 0
    
    for category, stocks in stock_categories.items():
        print(f"\n--- {category} Stocks ---")
        for stock in stocks:
            total_stocks += 1
            if train_stock_model(stock):
                successful_trains += 1
    
    print(f"\n=== Training Complete ===")
    print(f"Successfully trained: {successful_trains}/{total_stocks} models")

if __name__ == "__main__":
    main()