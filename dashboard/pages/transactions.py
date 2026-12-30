"""Screen 2 - searchable transaction table."""
import pandas as pd
import streamlit as st

from dashboard import api_client as api


def render():
    st.title("Transactions")
    c1, c2, c3 = st.columns([2, 2, 1])
    search = c1.text_input("Search by transaction ID")
    levels = c2.multiselect("Risk level", ["High", "Medium", "Low"])
    limit = c3.selectbox("Rows", [100, 200, 500], index=1)
    try:
        rows = api.transactions(limit=limit, search=search, risk_level=levels)
    except api.ApiError as e:
        st.error(f"Cannot reach API: {e}")
        return
    if not rows:
        st.info("No matching transactions.")
        return
    df = pd.DataFrame(rows)[["transaction_id", "amount", "fraud_probability", "risk_level", "prediction",
                             "created_at", "latency_ms"]]
    event = st.dataframe(
        df, hide_index=True, width="stretch", height=480, on_select="rerun", selection_mode="single-row",
        column_config={"fraud_probability": st.column_config.ProgressColumn("Fraud prob.", min_value=0, max_value=1, format="%.3f"),
                       "amount": st.column_config.NumberColumn("Amount", format="$%.2f"),
                       "created_at": st.column_config.DatetimeColumn("Timestamp", format="YYYY-MM-DD HH:mm:ss"),
                       "latency_ms": st.column_config.NumberColumn("Latency (ms)", format="%.1f")})
    sel = event.selection.rows
    if sel:
        tx_id = df.iloc[sel[0]]["transaction_id"]
        if st.button(f"Investigate {tx_id} →", type="primary"):
            st.session_state["selected_tx"] = tx_id
            st.switch_page(st.session_state["_pages"]["investigation"])
    else:
        st.caption("Select a row to open its investigation page.")
