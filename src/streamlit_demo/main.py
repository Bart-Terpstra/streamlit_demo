from pathlib import Path

import pandas as pd
import streamlit as st


DATA_FILE = Path(__file__).resolve().parents[2] / "data" / "example_data.csv"


def load_data() -> pd.DataFrame:
    return pd.read_csv(DATA_FILE)


def main() -> None:
    st.set_page_config(page_title="Eenvoudig Dashboard", page_icon="📊")
    st.title("Eenvoudig Streamlit Dashboard")
    st.write("Deze tabel is ingeladen vanuit een CSV-bestand.")

    df = load_data()
    st.dataframe(df, use_container_width=True)


if __name__ == "__main__":
    main()
