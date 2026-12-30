"""Screen 3 - why was this transaction flagged? (SHAP)"""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard import api_client as api


def render():
    st.title("Transaction investigation")
    try:
        recent = [a["transaction_id"] for a in api.alerts(limit=25, include_medium=True)]
    except api.ApiError as e:
        st.error(f"Cannot reach API: {e}")
        return

    default = st.session_state.get("selected_tx", "")
    tx_id = st.text_input("Transaction ID", value=default).strip()
    if recent:
        pick = st.selectbox("…or pick a recent alert", ["—", *recent])
        if pick != "—":
            tx_id = pick
    if not tx_id:
        st.info("Enter a transaction ID, or open one from the Transactions page.")
        return

    try:
        tx = api.transaction(tx_id)
        exp = api.explain(tx_id, top_k=12)
    except api.ApiError:
        st.warning(f"Transaction '{tx_id}' not found.")
        return

    color = api.RISK_COLORS[tx["risk_level"]]
    c = st.columns(4)
    c[0].metric("Fraud probability", f"{tx['fraud_probability']:.1%}")
    c[1].metric("Prediction", tx["prediction"])
    c[2].markdown(f"**Risk level**<br><span style='font-size:1.8rem;color:{color};font-weight:700'>{tx['risk_level']}</span>",
                  unsafe_allow_html=True)
    c[3].metric("Amount", f"${tx['amount']:,.2f}")

    st.subheader("What drove this prediction?")
    contribs = pd.DataFrame(exp["contributions"]).iloc[::-1]
    fig = go.Figure(go.Bar(
        x=contribs["shap_value"], y=contribs["feature"], orientation="h",
        marker_color=["#d64545" if v > 0 else "#2e75b6" for v in contribs["shap_value"]],
        customdata=contribs["value"], hovertemplate="%{y}<br>SHAP %{x:.3f}<br>value %{customdata:.3f}<extra></extra>"))
    fig.update_layout(height=420, margin=dict(l=0, r=0, t=10, b=0),
                      xaxis_title="SHAP value (log-odds). Red pushes toward fraud, blue toward legitimate")
    st.plotly_chart(fig, width="stretch")
    st.caption(f"Model baseline (average) log-odds: {exp['base_value_logodds']:.2f}. Features V1–V28 are anonymised "
               "PCA components, so SHAP shows *which* components mattered, not a business-readable reason.")

    left, right = st.columns(2)
    with left:
        st.subheader("Metadata")
        st.json({k: tx[k] for k in ("transaction_id", "created_at", "model_version", "latency_ms", "e2e_latency_ms")})
        if tx.get("ground_truth") is not None:
            st.caption("Simulation ground truth (recorded after prediction): "
                       + ("**confirmed fraud**" if tx["ground_truth"] == 1 else "**legitimate**"))
    with right:
        st.subheader("Input features")
        st.dataframe(pd.Series(tx["features"], name="value").to_frame(), height=300, width="stretch")
