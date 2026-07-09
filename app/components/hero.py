import streamlit as st

def show_hero():

    st.markdown(
        """
        <div style="
            background:linear-gradient(135deg,#0F172A,#1E293B);
            padding:45px;
            border-radius:18px;
            border:1px solid rgba(255,255,255,.08);
            margin-bottom:30px;
        ">

        <h1 style="
            font-size:44px;
            margin-bottom:8px;
            color:white;
        ">
        🛡 HireSafe AI
        </h1>

        <p style="
            font-size:18px;
            color:#CBD5E1;
            margin-bottom:20px;
        ">
        AI Powered Fraudulent Job Detection Platform
        </p>

        <div style="
            display:flex;
            gap:18px;
        ">

        <div style="
            background:#111827;
            padding:15px;
            border-radius:12px;
            flex:1;
        ">
        <h2>96%</h2>
        Accuracy
        </div>

        <div style="
            background:#111827;
            padding:15px;
            border-radius:12px;
            flex:1;
        ">
        <h2>98%</h2>
        ROC-AUC
        </div>

        <div style="
            background:#111827;
            padding:15px;
            border-radius:12px;
            flex:1;
        ">
        <h2>SHAP</h2>
        Explainable AI
        </div>

        </div>

        </div>
        """,
        unsafe_allow_html=True,
    )