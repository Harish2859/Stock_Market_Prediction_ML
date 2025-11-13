import os
from train_new_stocks import train_single_stock

# Original stocks that were already configured
original_stocks = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA', 'ROKU', 'CRWD', 'NET', 'DDOG', 'ZM', 'SPCE', 'PLTR', 'AMC', 'GME', 'BB']

# All stocks from README
all_stocks = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA', 'META', 'NVDA', 'BRK-B', 'UNH', 'JNJ', 
              'ROKU', 'CRWD', 'NET', 'DDOG', 'ZM', 'PTON', 'SNAP', 'TWLO', 'OKTA', 'ZS',
              'SPCE', 'PLTR', 'CLOV', 'AMC', 'GME', 'BB', 'NOK', 'SNDL']

def get_missing_stocks():
    """Find stocks that don't have trained models yet"""
    missing_stocks = []
    
    for stock in all_stocks:
        model_path = f'models/{stock}/model.keras'
        if not os.path.exists(model_path):
            missing_stocks.append(stock)
    
    return missing_stocks

def main():
    """Train only the missing stock models"""
    print("🔍 Checking for missing stock models...")
    
    missing_stocks = get_missing_stocks()
    
    if not missing_stocks:
        print("✅ All stock models are already trained!")
        return
    
    print(f"📋 Found {len(missing_stocks)} stocks without models:")
    for i, stock in enumerate(missing_stocks, 1):
        print(f"  {i:2d}. {stock}")
    
    print(f"\n🚀 Training {len(missing_stocks)} missing models...")
    
    successful_trains = 0
    failed_trains = []
    
    for i, stock in enumerate(missing_stocks, 1):
        print(f"\n🔄 Progress: {i}/{len(missing_stocks)} missing stocks")
        
        if train_single_stock(stock):
            successful_trains += 1
        else:
            failed_trains.append(stock)
    
    # Final summary
    print("\n" + "=" * 50)
    print("🎉 MISSING MODELS TRAINING COMPLETE!")
    print("=" * 50)
    print(f"✅ Successfully trained: {successful_trains}/{len(missing_stocks)} models")
    
    if failed_trains:
        print(f"❌ Failed stocks: {', '.join(failed_trains)}")
    
    # Check final status
    remaining_missing = get_missing_stocks()
    if not remaining_missing:
        print("🎯 All stock models are now available!")
    else:
        print(f"⚠️  Still missing models for: {', '.join(remaining_missing)}")

if __name__ == "__main__":
    main()