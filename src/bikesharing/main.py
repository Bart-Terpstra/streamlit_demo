"""Entry point for the Bike Sharing Streamlit app."""

import streamlit as st
from bikesharing.pages import (
    render_dataset_page,
    render_demand_explorer_page,
    render_forecast_page,
    render_regression_page,
    render_session_state_page,
)


def main() -> None:
    """Render the shell of the app and route to the selected page."""
    st.set_page_config(page_title="Bike Sharing Dashboard", page_icon="🚲", layout="wide")
    page = st.sidebar.radio(
        "Page",
        options=["Dataset", "Demand Explorer", "7-Day Forecast", "Regression Model", "Session State Management"],
        index=0,
    )

    if page == "Dataset":
        render_dataset_page()
    elif page == "Demand Explorer":
        render_demand_explorer_page()
    elif page == "7-Day Forecast":
        render_forecast_page()
    elif page == "Regression Model":
        render_regression_page()
    elif page == "Session State Management":
        render_session_state_page()
    else:
        st.error("Page not found.")


if __name__ == "__main__":
    main()
