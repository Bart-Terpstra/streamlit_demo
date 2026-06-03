"""Entry point for the Bike Sharing Streamlit app."""

import streamlit as st
from bikesharing.pages import (
    render_dataset_page,
    render_demand_explorer_page,
    render_regression_page,
)


def main() -> None:
    """Render the shell of the app and route to the selected page."""
    st.set_page_config(page_title="Bike Sharing Dashboard", page_icon="🚲", layout="wide")
    page = st.sidebar.selectbox(
        "Page",
        options=["Dataset", "Demand Explorer", "Regression Model"],
        index=0,
    )

    if page == "Dataset":
        render_dataset_page()
    elif page == "Demand Explorer":
        render_demand_explorer_page()
    else:
        render_regression_page()


if __name__ == "__main__":
    main()
