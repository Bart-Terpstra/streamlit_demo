from pathlib import Path
import os
import sys


def main() -> None:
    app_file = Path(__file__).with_name("main.py")
    os.execv(
        sys.executable,
        [sys.executable, "-m", "streamlit", "run", str(app_file)],
    )
