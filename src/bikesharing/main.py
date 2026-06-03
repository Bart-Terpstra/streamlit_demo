"""Entry point for the Bike Sharing Streamlit app."""

import streamlit as st
from bikesharing.pages import (
    render_dataset_page,
    render_demand_explorer_page,
    render_forecast_page,
    render_regression_page,
    render_session_state_page,
    render_layout_page,
)


def main() -> None:
    """Render the app shell and route pages via Streamlit navigation."""
    st.set_page_config(page_title="Bike Sharing Dashboard", page_icon="🚲", layout="wide")
    pages = [
        st.Page(render_dataset_page, title="Dataset", url_path="dataset"),
        st.Page(
            render_demand_explorer_page,
            title="Demand Explorer",
            url_path="demand-explorer",
        ),
        st.Page(
            render_regression_page,
            title="Regression Model",
            url_path="regression-model",
        ),        
        st.Page(render_forecast_page, title="7-Day Forecast", url_path="forecast"),
        st.Page(
            render_session_state_page,
            title="Session State Management",
            url_path="session-state-management",
        ),
        st.Page(
            render_layout_page,
            title="Layout Demo",
            url_path="layout-demo",
        )
    ]
    navigation = st.navigation(pages, position="sidebar")
    navigation.run()


if __name__ == "__main__":
    main()
