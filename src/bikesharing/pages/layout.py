"""Page that demonstrates layout capabilities in Streamlit."""
import streamlit as st

def render() -> None:
    """Render a page showcasing Streamlit's layout features.
    
    Shows how Streamlit components are automatically translated to HTML elements
    with specific CSS classes.
    """
    with st.container():
        col1, col2, col3 = st.columns(3)

        with col1:
            st.header("A cat")
            st.image("https://static.streamlit.io/examples/cat.jpg", width=400)

        with col2:
            st.header("A dog")
            st.image("https://static.streamlit.io/examples/dog.jpg", width=400)

        with col3:
            st.header("An owl")
            st.image("https://static.streamlit.io/examples/owl.jpg", width=400)

    with st.container(height=400):
        col1, col2, col3 = st.columns(3)

        with col1:
            st.header("A cat")
            st.image("https://static.streamlit.io/examples/cat.jpg", width=400)

        with col2:
            st.header("A dog")
            st.image("https://static.streamlit.io/examples/dog.jpg", width=400)

        with col3:
            st.header("An owl")
            st.image("https://static.streamlit.io/examples/owl.jpg", width=400)            