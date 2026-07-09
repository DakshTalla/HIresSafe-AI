import streamlit as st

def show_metrics(acc, roc, f1):

    a,b,c = st.columns(3)

    with a:
        st.metric(
            "Accuracy",
            acc,
            "+2.3%"
        )

    with b:
        st.metric(
            "ROC-AUC",
            roc,
            "+1.4%"
        )

    with c:
        st.metric(
            "F1 Score",
            f1,
            "+3.1%"
        )