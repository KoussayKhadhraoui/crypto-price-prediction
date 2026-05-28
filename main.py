"""
Entry point — run this to train all models then launch the app.

Usage:
    python main.py --train     # Train models for all CSVs in data/raw/
    python main.py --app       # Launch Streamlit app only
    python main.py             # Train + Launch
"""
import argparse, os, subprocess, sys

def train():
    print("\n🚀 Starting training pipeline...")
    subprocess.run([sys.executable, "src/train.py"], check=True)

def launch_app():
    print("\n🌐 Launching Streamlit app...")
    subprocess.run(["streamlit", "run", "app.py"], check=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true", help="Train models only")
    parser.add_argument("--app",   action="store_true", help="Launch app only")
    args = parser.parse_args()

    if args.train:
        train()
    elif args.app:
        launch_app()
    else:
        train()
        launch_app()"""
Entry point — run this to train all models then launch the app.

Usage:
    python main.py --train     # Train models for all CSVs in data/raw/
    python main.py --app       # Launch Streamlit app only
    python main.py             # Train + Launch
"""
import argparse, os, subprocess, sys

def train():
    print("\n🚀 Starting training pipeline...")
    subprocess.run([sys.executable, "src/train.py"], check=True)

def launch_app():
    print("\n🌐 Launching Streamlit app...")
    subprocess.run(["streamlit", "run", "app.py"], check=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true", help="Train models only")
    parser.add_argument("--app",   action="store_true", help="Launch app only")
    args = parser.parse_args()

    if args.train:
        train()
    elif args.app:
        launch_app()
    else:
        train()
        launch_app()