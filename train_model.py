import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from keras.layers import Dense, Dropout, LSTM
from keras.models import Sequential
import os

# Download stock data
start = '2012-01-01'
end = '2022-12-31'
stock = 'GOOG'

print("Downloading stock data...")
data = yf.download(stock, start, end)
data.reset_index(inplace=True)

# Calculate moving averages
ma_100_days = data.Close.rolling(100).mean()
ma_200_days = data.Close.rolling(200).mean()

# Drop NaN values
data.dropna(inplace=True)

# Split data into train and test
data_train = pd.DataFrame(data.Close[0: int(len(data)*0.80)])
data_test = pd.DataFrame(data.Close[int(len(data)*0.80): len(data)])

print(f"Training data shape: {data_train.shape[0]}")
print(f"Test data shape: {data_test.shape[0]}")

# Scale the training data
scaler = MinMaxScaler(feature_range=(0,1))
data_train_scale = scaler.fit_transform(data_train)

# Prepare training data
x = []
y = []

for i in range(100, data_train_scale.shape[0]):
    x.append(data_train_scale[i-100:i])
    y.append(data_train_scale[i,0])

x, y = np.array(x), np.array(y)

print("Building LSTM model...")
# Build the LSTM model
model = Sequential()
model.add(LSTM(units = 50, activation = 'relu', return_sequences = True,
               input_shape = ((x.shape[1],1))))
model.add(Dropout(0.2))

model.add(LSTM(units = 60, activation='relu', return_sequences = True))
model.add(Dropout(0.3))

model.add(LSTM(units = 80, activation = 'relu', return_sequences = True))
model.add(Dropout(0.4))

model.add(LSTM(units = 120, activation = 'relu'))
model.add(Dropout(0.5))

model.add(Dense(units =1))

# Compile the model
model.compile(optimizer = 'adam', loss = 'mean_squared_error')

print("Training model...")
# Train the model
model.fit(x, y, epochs = 50, batch_size = 32, verbose = 1)

# Create directory if it doesn't exist
model_dir = 'models'
if not os.path.exists(model_dir):
    os.makedirs(model_dir)

# Save the model
model_path = os.path.join(model_dir, 'Stock_Predictions_Model.keras')
model.save(model_path)
print(f"Model saved to: {model_path}")

# Also save the scaler for later use
import pickle
scaler_path = os.path.join(model_dir, 'scaler.pkl')
with open(scaler_path, 'wb') as f:
    pickle.dump(scaler, f)
print(f"Scaler saved to: {scaler_path}")

print("Training completed successfully!")