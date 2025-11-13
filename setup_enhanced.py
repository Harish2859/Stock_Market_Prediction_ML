import subprocess
import sys

def install_requirements():
    """Install enhanced requirements"""
    print("🚀 Installing enhanced UI requirements...")
    
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "plotly"])
        print("✅ Plotly installed successfully!")
        
        print("\n🎉 Enhanced UI setup complete!")
        print("Run: streamlit run app_enhanced.py")
        
    except subprocess.CalledProcessError as e:
        print(f"❌ Error installing requirements: {e}")

if __name__ == "__main__":
    install_requirements()