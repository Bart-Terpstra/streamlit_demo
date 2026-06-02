from pathlib import Path

import pandas as pd
import streamlit as st


DATA_FILE = Path(__file__).resolve().parents[2] / "data" / "example_data.csv"


def _load_data() -> pd.DataFrame:
    return pd.read_csv(DATA_FILE)


def main() -> None:
    st.set_page_config(page_title="Simple Dashboard", page_icon="📊")
    st.title("Simple Streamlit Dashboard")
    st.write("This table is loaded from a CSV file.")

    df = _load_data()
    st.dataframe(df, width="stretch")


if __name__ == "__main__":
    main()
