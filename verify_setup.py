"""Verify LangChain and related packages are installed."""
import sys
print(f"Python version: {sys.version}")

# Verify key packages are installed
try:
    import langchain
    import langchain_core
    print(f"[OK] LangChain version: {langchain.__version__}")
    print("[OK] All core packages installed successfully!")
except ImportError as e:
    print(f"Error: {e}")
    print("Please ensure all packages are installed correctly.")
    print("Run: pip install -r requirements.txt")
