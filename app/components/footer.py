import streamlit as st

def show_footer():

    st.markdown("---")

    st.markdown(
        """
        <center>

        <h4>HireSafe AI</h4>

        AI Powered Fraud Detection System

        <br>

        Built using

        <b>Python • Streamlit • Scikit-Learn • NLP • SHAP • SQLite</b>

        <br><br>

        © 2026

        </center>
        """,
        unsafe_allow_html=True,
    )