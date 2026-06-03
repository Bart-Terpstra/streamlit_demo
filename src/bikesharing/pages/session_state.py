"""Page that explains session state management in Streamlit."""

import streamlit as st


def render() -> None:
    """Render the session state management page with a simple counter example.

    Returns:
        None: This function renders Streamlit components as side effects.
    """
    st.title("Example: Session State Management")
    
    if "counter" not in st.session_state:
        st.session_state.counter = 0
    if st.button("Increment Counter"):
        st.session_state.counter += 1

    st.write(f"Counter value: {st.session_state.counter}")
    st.write(f"Full content of session state: {st.session_state}")