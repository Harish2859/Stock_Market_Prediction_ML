# 📈 Stock Market Prediction ML

An advanced machine learning application for predicting stock prices using LSTM neural networks with support for multiple market cap categories.

## 🚀 Quick Start

### Option 1: Automated Setup
```bash
python setup.py
```

### Option 2: Manual Setup
```bash
# Install dependencies
pip install -r requirements.txt

# Train models for multiple stocks
python train_multiple_models.py

# Run the app
streamlit run app.py
```

## 📊 Features

### Stock Categories
- **Large Cap**: AAPL, MSFT, GOOGL, AMZN, TSLA, META, NVDA, BRK-B, UNH, JNJ
- **Mid Cap**: ROKU, CRWD, NET, DDOG, ZM, PTON, SNAP, TWLO, OKTA, ZS  
- **Small Cap**: SPCE, PLTR, CLOV, AMC, GME, BB, NOK, SNDL

### Analytics
- **Real-time Metrics**: Current price, daily change, volume
- **Technical Analysis**: 50, 100, 200-day moving averages
- **AI Predictions**: LSTM neural network forecasts
- **Performance Metrics**: MAE, RMSE, MAPE accuracy scores
- **Interactive Charts**: Price trends and volume analysis

### Model Architecture
- **Deep LSTM**: 4-layer neural network
- **Dropout Regularization**: Prevents overfitting
- **Sequence Learning**: Uses 100-day historical patterns
- **Scalable Training**: Individual models per stock

## 🛠️ Technical Details

### Data Processing
- **Historical Range**: 2015-2024 (10 years)
- **Train/Test Split**: 80/20
- **Normalization**: MinMax scaling (0-1)
- **Sequence Length**: 100 days

### Model Performance
- **High Accuracy**: MAPE < 5% 🎯
- **Good Accuracy**: MAPE < 10% 📊  
- **Moderate Accuracy**: MAPE > 10% ⚠️

## 📁 Project Structure
```
Stock_Market_Prediction_ML/
├── app.py                      # Main Streamlit application
├── train_model.py             # Single stock trainer
├── train_multiple_models.py   # Multi-stock trainer
├── setup.py                   # Automated setup script
├── requirements.txt           # Python dependencies
├── models/                    # Trained models directory
│   ├── AAPL/
│   ├── GOOGL/
│   └── ...
└── README.md                  # This file
```

## 🎯 Usage Examples

1. **Select Category**: Choose Large/Mid/Small Cap
2. **Pick Stock**: Select from dropdown or enter custom symbol
3. **View Analysis**: See real-time data and moving averages
4. **Check Predictions**: Compare AI forecasts vs actual prices
5. **Assess Accuracy**: Review model performance metrics

## 🔧 Customization

### Add New Stocks
Edit `stock_categories` in both `app.py` and `train_multiple_models.py`:
```python
stock_categories = {
    'Your Category': ['SYMBOL1', 'SYMBOL2', ...]
}
```

### Adjust Model Parameters
- **Epochs**: Change training duration
- **Batch Size**: Modify learning batch size
- **LSTM Units**: Adjust network complexity
- **Sequence Length**: Change historical window

## 📋 Requirements
- Python 3.8+
- TensorFlow/Keras
- Streamlit
- yfinance
- pandas, numpy
- matplotlib
- scikit-learn

## 🚨 Notes
- First run requires model training (10-15 minutes)
- Models are cached for faster subsequent loads
- Internet connection needed for real-time data
- Some stocks may have insufficient historical data

---
*Built with ❤️ using Python, TensorFlow, and Streamlit*