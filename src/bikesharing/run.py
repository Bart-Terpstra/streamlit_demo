"""CLI runner that starts the Bike Sharing Streamlit app."""

from pathlib import Path
import os
import sys


def main() -> None:
    """Launch streamlit run for the package main module."""
    app_file = Path(__file__).with_name("main.py")
    os.execv(
        sys.executable,
        [sys.executable, "-m", "streamlit", "run", str(app_file)],
    )
