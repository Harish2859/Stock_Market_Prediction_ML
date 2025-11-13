import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from keras.layers import Dense, Dropout, LSTM
from keras.models import Sequential
import os
import pickle

# All stocks from README
all_stocks = {
    'Large Cap': ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA', 'META', 'NVDA', 'BRK-B', 'UNH', 'JNJ'],
    'Mid Cap': ['ROKU', 'CRWD', 'NET', 'DDOG', 'ZM', 'PTON', 'SNAP', 'TWLO', 'OKTA', 'ZS'],
    'Small Cap': ['SPCE', 'PLTR', 'CLOV', 'AMC', 'GME', 'BB', 'NOK', 'SNDL']
}

def train_single_stock(stock_symbol):
    """Train LSTM model for a single stock"""
    print(f"\n{'='*50}")
    print(f"Training model for {stock_symbol}")
    print(f"{'='*50}")
    
    # Check if model already exists
    model_dir = f'models/{stock_symbol}'
    if os.path.exists(f'{model_dir}/model.keras'):
        print(f"⚠️  Model already exists for {stock_symbol}")
        overwrite = input("Overwrite? (y/n): ").lower().strip()
        if overwrite != 'y':
            print(f"Skipping {stock_symbol}")
            return False
    
    # Download data
    start = '2015-01-01'
    end = '2024-12-31'
    
    try:
        print(f"📥 Downloading data for {stock_symbol}...")
        data = yf.download(stock_symbol, start, end)
        if data.empty:
            print(f"❌ No data found for {stock_symbol}")
            return False
            
        data.reset_index(inplace=True)
        data.dropna(inplace=True)
        
        if len(data) < 500:
            print(f"❌ Insufficient data for {stock_symbol} ({len(data)} days)")
            return False
            
        print(f"✅ Downloaded {len(data)} days of data")
            
    except Exception as e:
        print(f"❌ Error downloading data for {stock_symbol}: {e}")
        return False
    
    # Prepare data
    print("🔄 Preparing training data...")
    data_train = pd.DataFrame(data.Close[0: int(len(data)*0.80)])
    scaler = MinMaxScaler(feature_range=(0,1))
    data_train_scale = scaler.fit_transform(data_train)
    
    # Create sequences
    x, y = [], []
    for i in range(100, data_train_scale.shape[0]):
        x.append(data_train_scale[i-100:i])
        y.append(data_train_scale[i,0])
    
    x, y = np.array(x), np.array(y)
    
    if len(x) < 50:
        print(f"❌ Insufficient sequences for {stock_symbol} ({len(x)} sequences)")
        return False
    
    print(f"✅ Created {len(x)} training sequences")
    
    # Build model
    print("🏗️  Building LSTM model...")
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
    
    # Train model
    print("🚀 Training model (this may take a few minutes)...")
    history = model.fit(x, y, epochs=25, batch_size=32, verbose=1, validation_split=0.1)
    
    # Save model and scaler
    print("💾 Saving model...")
    os.makedirs(model_dir, exist_ok=True)
    
    model.save(f'{model_dir}/model.keras')
    with open(f'{model_dir}/scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    
    # Calculate final loss
    final_loss = history.history['loss'][-1]
    print(f"✅ Model saved for {stock_symbol}")
    print(f"📊 Final training loss: {final_loss:.6f}")
    
    return True

def main():
    """Train models for all stocks one by one"""
    print("🎯 Stock Market Prediction Model Training")
    print("=" * 50)
    
    # Create main models directory
    os.makedirs('models', exist_ok=True)
    
    # Get all unique stocks
    all_stock_symbols = []
    for category, stocks in all_stocks.items():
        all_stock_symbols.extend(stocks)
    
    # Remove duplicates and sort
    unique_stocks = sorted(list(set(all_stock_symbols)))
    
    print(f"📋 Found {len(unique_stocks)} unique stocks to train:")
    for i, stock in enumerate(unique_stocks, 1):
        print(f"  {i:2d}. {stock}")
    
    print("\n" + "=" * 50)
    
    successful_trains = 0
    failed_trains = []
    
    for i, stock in enumerate(unique_stocks, 1):
        print(f"\n🔄 Progress: {i}/{len(unique_stocks)} stocks")
        
        if train_single_stock(stock):
            successful_trains += 1
            print(f"✅ Successfully trained {stock}")
        else:
            failed_trains.append(stock)
            print(f"❌ Failed to train {stock}")
        
        # Show progress
        remaining = len(unique_stocks) - i
        if remaining > 0:
            print(f"⏳ {remaining} stocks remaining...")
    
    # Final summary
    print("\n" + "=" * 60)
    print("🎉 TRAINING COMPLETE!")
    print("=" * 60)
    print(f"✅ Successfully trained: {successful_trains}/{len(unique_stocks)} models")
    
    if failed_trains:
        print(f"❌ Failed stocks: {', '.join(failed_trains)}")
    else:
        print("🎯 All stocks trained successfully!")
    
    print("\n🚀 You can now run: streamlit run app.py")

if __name__ == "__main__":
    main()