#!/usr/bin/env python3
import os
import sys
import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent

def install_requirements():
    print("Installing Python dependencies...")
    os.chdir(PROJECT_ROOT)
    subprocess.run([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"], check=True)

def install_playwright():
    print("Installing Playwright browsers...")
    subprocess.run([sys.executable, "-m", "playwright", "install", "chromium"], check=True)
    subprocess.run([sys.executable, "-m", "playwright", "install-deps"], check=True)

def create_directories():
    print("Creating project directories...")
    (PROJECT_ROOT / "models" / "checkpoints").mkdir(parents=True, exist_ok=True)
    (PROJECT_ROOT / "logs").mkdir(parents=True, exist_ok=True)

def main():
    print("=" * 50)
    print("Snow Rider 3D AI Trainer - Setup")
    print("=" * 50)
    
    create_directories()
    install_requirements()
    
    try:
        import playwright
        print("Playwright already installed")
    except ImportError:
        install_playwright()
    
    print("\n" + "=" * 50)
    print("Setup complete!")
    print("=" * 50)
    print("\nTo start training, run:")
    print("  python backend/server.py")
    print("\nThen open http://localhost:3000 in your browser")

if __name__ == "__main__":
    main()
