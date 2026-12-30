"""Streamlit entrypoint:  streamlit run dashboard/app.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st  # noqa: E402

from dashboard import api_client  # noqa: E402
from dashboard.pages import investigation, monitoring, performance, transactions  # noqa: E402

st.set_page_config(page_title="Fraud Monitoring", page_icon="🛡️", layout="wide")

pages = {
    "monitoring": st.Page(monitoring.render, title="Monitoring", icon="📈", url_path="monitoring", default=True),
    "transactions": st.Page(transactions.render, title="Transactions", icon="🔎", url_path="transactions"),
    "investigation": st.Page(investigation.render, title="Investigation", icon="🕵️", url_path="investigation"),
    "performance": st.Page(performance.render, title="Model performance", icon="🎯", url_path="performance"),
}
st.session_state["_pages"] = pages

with st.sidebar:
    st.caption("System status")
    try:
        h = api_client.health()
        st.success(f"API {h['status']} · model v{h['model_version']}" if h["model_loaded"] else "API up, model missing")
    except api_client.ApiError:
        st.error("API unreachable")
    st.caption(f"API: {api_client.API_URL}")

st.navigation(list(pages.values())).run()
