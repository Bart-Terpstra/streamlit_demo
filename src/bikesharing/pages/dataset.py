"""Dataset page rendering for the Bike Sharing app."""

import pandas as pd
import streamlit as st

from bikesharing.data import enrich_labels, load_day_data, load_hour_data


def render() -> None:
    """Render the dataset page with day/hour granularity selection.

    Returns:
        None: This function renders Streamlit components as side effects.
    """
    st.title("Bike Sharing - Dataset")
    st.write("Overview of the bike sharing data.")

    granularity = st.selectbox("Dataset", options=["Per day", "Per hour"], index=0)
    if granularity == "Per day":
        df: pd.DataFrame = enrich_labels(load_day_data())
    else:
        df = enrich_labels(load_hour_data())

    st.metric("Nr rows", f"{len(df)}")
    st.dataframe(df, width="stretch")
