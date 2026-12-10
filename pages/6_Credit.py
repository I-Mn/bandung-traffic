"""Credit page - Bandung Raya Traffic Forecasting."""

import streamlit as st

st.set_page_config(
    page_title="Credit | Lalu Lintas Bandung Raya",
    page_icon="👥",
    layout="wide",
)

st.title("👥 Credit")
st.caption("Tim Pengembang — Lalu Lintas Bandung Raya (Forecasting & Monitoring)")

members = [
    "Kautsar Muhammad Mizan",
    "Rifky Muafy",
    "Muhammad Fadil Talei",
]

cols = st.columns(len(members))
for col, name in zip(cols, members):
    with col.container(border=True):
        st.markdown(f"### {name}")
        st.caption("Tim Pengembang")
