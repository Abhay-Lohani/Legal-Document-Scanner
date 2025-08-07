#!/usr/bin/env python3
"""
Legal Document Simplifier - Run Script
======================================

This script provides an easy way to run the Legal Document Simplifier app.
It handles setup, model downloading, and launches the Streamlit interface.

Usage:
    python run.py
    python run.py --port 8501
    python run.py --help
"""

import argparse
import subprocess
import sys
import os
from pathlib import Path

def check_python_version():
    """Check if Python version is compatible"""
    if sys.version_info < (3, 7):
        print("Error: Python 3.7 or higher is required")
        sys.exit(1)

def install_requirements():
    """Install required packages"""
    try:
        print("Installing required packages...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("Packages installed successfully!")
    except subprocess.CalledProcessError:
        print("Error: Failed to install required packages")
        sys.exit(1)

def download_nltk_data():
    """Download required NLTK data"""
    try:
        print("Downloading NLTK data...")
        import nltk
        nltk.download('punkt', quiet=True)
        nltk.download('punkt_tab', quiet=True)
        print("NLTK data downloaded successfully!")
    except Exception as e:
        print(f"Warning: Could not download NLTK data: {e}")

def run_streamlit(port=8501):
    """Run the Streamlit app"""
    try:
        print(f"Starting Legal Document Simplifier on port {port}...")
        print("The app will open in your browser automatically.")
        print("First run may take a few minutes to download the AI model.")
        print("Press Ctrl+C to stop the app.")
        print("-" * 50)
        
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", "app.py",
            "--server.port", str(port),
            "--server.headless", "true"
        ])
    except KeyboardInterrupt:
        print("\nApp stopped by user.")
    except Exception as e:
        print(f"Error running the app: {e}")
        sys.exit(1)

def main():
    parser = argparse.ArgumentParser(description="Legal Document Simplifier")
    parser.add_argument("--port", type=int, default=8501, help="Port to run the app on (default: 8501)")
    parser.add_argument("--install", action="store_true", help="Install requirements only")
    parser.add_argument("--download", action="store_true", help="Download NLTK data only")
    
    args = parser.parse_args()
    
    # Check Python version
    check_python_version()
    
    # Check if app.py exists
    if not Path("app.py").exists():
        print("Error: app.py not found. Make sure you're in the correct directory.")
        sys.exit(1)
    
    if args.install:
        install_requirements()
        return
    
    if args.download:
        download_nltk_data()
        return
    
    # Install requirements if needed
    try:
        import streamlit
        import transformers
        import torch
        print("Required packages already installed.")
    except ImportError:
        install_requirements()
    
    # Download NLTK data
    download_nltk_data()
    
    # Run the app
    run_streamlit(args.port)

if __name__ == "__main__":
    main() 