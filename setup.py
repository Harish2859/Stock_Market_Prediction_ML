#!/usr/bin/env python3
"""
Quick Setup Script for Stock Market Prediction ML
"""
import subprocess
import sys
import os

def install_requirements():
    """Install required packages"""
    print("Installing required packages...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✓ Requirements installed successfully!")
        return True
    except subprocess.CalledProcessError:
        print("❌ Failed to install requirements")
        return False

def train_sample_models():
    """Train a few sample models"""
    print("\nTraining sample models (this may take 10-15 minutes)...")
    try:
        subprocess.check_call([sys.executable, "train_multiple_models.py"])
        print("✓ Sample models trained successfully!")
        return True
    except subprocess.CalledProcessError:
        print("❌ Failed to train models")
        return False

def run_app():
    """Launch the Streamlit app"""
    print("\nLaunching Stock Market Predictor...")
    try:
        subprocess.check_call([sys.executable, "-m", "streamlit", "run", "app.py"])
    except KeyboardInterrupt:
        print("\n👋 App closed by user")
    except subprocess.CalledProcessError:
        print("❌ Failed to launch app")

def main():
    print("🚀 Stock Market Prediction ML Setup")
    print("=" * 40)
    
    # Check if models exist
    if os.path.exists('models') and os.listdir('models'):
        print("✓ Models found! Launching app...")
        run_app()
        return
    
    # Install requirements
    if not install_requirements():
        return
    
    # Ask user about training
    response = input("\nTrain sample models now? (y/n): ").lower().strip()
    if response in ['y', 'yes']:
        if train_sample_models():
            run_app()
    else:
        print("\n📝 To train models later, run: python train_multiple_models.py")
        print("📱 To launch app, run: streamlit run app.py")

if __name__ == "__main__":
    main()