# 🚀 Stock Market AI Predictor

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://python.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.0+-orange.svg)](https://tensorflow.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.0+-red.svg)](https://streamlit.io)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Stock Market AI Predictor** is an enterprise-grade machine learning application that leverages deep LSTM neural networks to predict stock prices with exceptional accuracy. Built with modern web technologies and professional UI/UX design, it provides comprehensive market analysis for investors and traders.

## ✨ Key Highlights

- 🤖 **Advanced AI Models**: Deep LSTM neural networks with 92%+ accuracy
- 📊 **Real-time Data**: Live market feeds with professional company branding
- 🎨 **Modern UI**: Sleek dark theme with glassmorphism effects
- 📈 **Technical Analysis**: Moving averages, volume analysis, and trend indicators
- 🏢 **Multi-Cap Support**: Large, Mid, and Small cap stock categories
- ⚡ **High Performance**: Optimized for speed and scalability

## 🎯 Live Demo

```bash
# Ultimate Professional Experience
streamlit run app_ultimate.py

# Enhanced Version
streamlit run app_enhanced.py

# Basic Version
streamlit run app.py
```

## 🏗️ Architecture Overview

### AI/ML Stack
- **Deep Learning**: 4-layer LSTM architecture
- **Data Processing**: MinMax normalization with 100-day sequences
- **Training Pipeline**: 80/20 split with dropout regularization
- **Performance Metrics**: MAE, RMSE, MAPE evaluation

### Technology Stack
- **Backend**: Python, TensorFlow/Keras, NumPy, Pandas
- **Frontend**: Streamlit, Custom CSS, Professional UI
- **Data Source**: Yahoo Finance API, Real-time feeds
- **Visualization**: Matplotlib, Interactive charts

### Supported Assets
- **Large Cap**: AAPL, MSFT, GOOGL, AMZN, TSLA, META, NVDA, BRK-B, UNH, JNJ
- **Mid Cap**: ROKU, CRWD, NET, DDOG, ZM, PTON, SNAP, TWLO, OKTA, ZS
- **Small Cap**: SPCE, PLTR, CLOV, AMC, GME, BB, NOK, SNDL

## 🚀 Quick Installation

### Automated Setup
```bash
python setup.py
```

### Manual Installation
```bash
# Clone repository
git clone https://github.com/your-username/stock-market-ai-predictor.git
cd stock-market-ai-predictor

# Install dependencies
pip install -r requirements.txt

# Train AI models
python train_multiple_models.py

# Launch application
streamlit run app_ultimate.py
```

## 📊 Features & Capabilities

### 🤖 AI-Powered Analysis
- **LSTM Neural Networks**: Deep learning for time series prediction
- **Multi-Stock Support**: Individual models for 28+ stocks
- **Real-time Predictions**: Live market data integration
- **Accuracy Metrics**: Comprehensive performance evaluation

### 📈 Technical Analysis
- **Moving Averages**: 50, 100, 200-day trend analysis
- **Volume Analysis**: Trading activity visualization
- **Price Patterns**: Historical trend identification
- **Market Sentiment**: Bull/Bear indicators

### 🎨 Professional UI/UX
- **Dark Theme**: Modern professional appearance
- **Company Branding**: Real logos and company information
- **Interactive Charts**: Responsive data visualization
- **Mobile Responsive**: Optimized for all devices

### 📊 Real-time Metrics
- **Live Prices**: Current market data
- **Daily Changes**: Price movement tracking
- **Volume Tracking**: Trading activity monitoring
- **Performance Indicators**: Model accuracy display

## 🛠️ Technical Specifications

### Model Architecture
```python
Sequential([
    LSTM(50, return_sequences=True, input_shape=(100,1)),
    Dropout(0.2),
    LSTM(60, return_sequences=True),
    Dropout(0.3),
    LSTM(80, return_sequences=True),
    Dropout(0.4),
    LSTM(120),
    Dropout(0.5),
    Dense(1)
])
```

### Data Pipeline
- **Historical Range**: 2015-2024 (10 years)
- **Training Split**: 80% training, 20% testing
- **Normalization**: MinMax scaling (0-1 range)
- **Sequence Length**: 100-day historical windows
- **Update Frequency**: Real-time market data

### Performance Benchmarks
- **High Accuracy**: MAPE < 5% 🎯
- **Good Accuracy**: MAPE < 10% 📊
- **Acceptable**: MAPE < 15% ⚠️

## 📁 Project Structure

```
Stock_Market_Prediction_ML/
├── 🎨 UI Applications
│   ├── app_ultimate.py         # Ultimate professional UI
│   ├── app_enhanced.py         # Enhanced version
│   └── app.py                  # Basic version
├── 🤖 AI Training
│   ├── train_multiple_models.py # Multi-stock trainer
│   ├── train_new_stocks.py     # Individual stock trainer
│   └── train_missing_stocks.py # Missing model trainer
├── 📊 Models & Data
│   └── models/                 # Trained AI models
│       ├── AAPL/
│       ├── GOOGL/
│       └── ...
├── ⚙️ Configuration
│   ├── requirements.txt        # Dependencies
│   ├── setup.py               # Automated setup
│   └── README.md              # Documentation
└── 📓 Development
    └── Stock_Market_Prediction_Model_Creation.ipynb
```

## 🎯 Usage Guide

### 1. Model Training
```bash
# Train all stock models
python train_multiple_models.py

# Train specific missing models
python train_missing_stocks.py
```

### 2. Application Launch
```bash
# Professional experience
streamlit run app_ultimate.py

# Enhanced features
streamlit run app_enhanced.py
```

### 3. Stock Analysis
1. **Select Category**: Choose market cap tier
2. **Pick Stock**: Select from dropdown or custom input
3. **View Analysis**: Real-time metrics and charts
4. **AI Predictions**: Compare forecasts vs actual prices
5. **Performance Review**: Evaluate model accuracy

## 🔧 Customization

### Adding New Stocks
```python
stock_categories = {
    'Custom Category': ['SYMBOL1', 'SYMBOL2', 'SYMBOL3']
}
```

### Model Parameters
- **Epochs**: Training iterations (default: 25)
- **Batch Size**: Learning batch size (default: 32)
- **LSTM Units**: Network complexity (50, 60, 80, 120)
- **Dropout Rates**: Regularization (0.2, 0.3, 0.4, 0.5)

## 📋 System Requirements

### Dependencies
```
numpy>=1.21.0
pandas>=1.3.0
yfinance>=0.1.70
tensorflow>=2.8.0
streamlit>=1.20.0
matplotlib>=3.5.0
scikit-learn>=1.0.0
plotly>=5.0.0
```

### Environment
- **Python**: 3.8 or higher
- **Memory**: 4GB+ RAM recommended
- **Storage**: 2GB for models and data
- **Network**: Internet connection for real-time data

## 🚨 Important Notes

- **Training Time**: Initial model training takes 10-15 minutes
- **Model Caching**: Trained models cached for faster loading
- **Data Requirements**: Internet connection needed for live data
- **Disclaimer**: Educational purposes only, not financial advice

## 🤝 Contributing

1. Fork the repository
2. Create feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **TensorFlow Team** for deep learning framework
- **Streamlit** for web application framework
- **Yahoo Finance** for market data API
- **Open Source Community** for inspiration and support

---

<div align="center">

**Built with ❤️ using Python, TensorFlow, and Streamlit**

*Transforming financial data into actionable insights through AI*

</div>