"""Screen 1 - live operational monitoring (NOT offline model evaluation)."""
import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard import api_client as api


@st.fragment(run_every="3s")
def _live():
    try:
        m, vol, recent = api.metrics(), api.volume(), api.transactions(limit=15)
    except api.ApiError as e:
        st.error(f"Cannot reach API: {e}")
        return

    c = st.columns(6)
    c[0].metric("Total transactions", f"{m['total_transactions']:,}")
    c[1].metric("Fraud detected", f"{m['fraud_detected']:,}")
    c[2].metric("Fraud rate", f"{m['fraud_rate'] * 100:.2f}%")
    c[3].metric("Avg inference latency", f"{m['avg_inference_latency_ms']:.1f} ms")
    c[4].metric("Avg end-to-end latency", f"{m['avg_e2e_latency_ms']:.1f} ms",
                help="Handler start → DB commit. Excludes network and request parsing.")
    c[5].metric("Throughput", f"{m['throughput_tps']:.1f} tx/s")

    left, right = st.columns([2, 1])
    with left:
        st.subheader("Transaction volume")
        if vol:
            d = pd.DataFrame(vol)
            d["created_at"] = pd.to_datetime(d["created_at"])
            span = (d.created_at.max() - d.created_at.min()).total_seconds()
            freq = "1s" if span < 120 else "10s" if span < 1800 else "1min"
            g = d.set_index("created_at").groupby([pd.Grouper(freq=freq), "risk_level"]).size().reset_index(name="count")
            fig = px.bar(g, x="created_at", y="count", color="risk_level", color_discrete_map=api.RISK_COLORS,
                         category_orders={"risk_level": ["Low", "Medium", "High"]})
            fig.update_layout(height=320, margin=dict(l=0, r=0, t=10, b=0), xaxis_title=None, legend_title=None)
            st.plotly_chart(fig, width="stretch", key="vol")
        else:
            st.info("No transactions yet. Start the simulator: `python -m simulator.transaction_generator`")
    with right:
        st.subheader("Risk distribution")
        dist = m["risk_distribution"]
        if sum(dist.values()):
            fig = px.pie(names=list(dist), values=list(dist.values()), hole=0.5, color=list(dist),
                         color_discrete_map=api.RISK_COLORS)
            fig.update_layout(height=320, margin=dict(l=0, r=0, t=10, b=0), legend_title=None)
            st.plotly_chart(fig, width="stretch", key="risk")

    st.subheader("Live feed")
    if recent:
        df = pd.DataFrame(recent)[["created_at", "transaction_id", "amount", "fraud_probability", "risk_level",
                                   "prediction", "latency_ms"]]
        df["created_at"] = pd.to_datetime(df["created_at"]).dt.strftime("%H:%M:%S")
        st.dataframe(df.style.map(lambda v: f"color:{api.RISK_COLORS.get(v, 'inherit')};font-weight:600",
                                  subset=["risk_level"]),
                     hide_index=True, width="stretch", height=300,
                     column_config={"fraud_probability": st.column_config.ProgressColumn(
                         "Fraud prob.", min_value=0, max_value=1, format="%.3f"),
                         "amount": st.column_config.NumberColumn("Amount", format="$%.2f"),
                         "latency_ms": st.column_config.NumberColumn("Latency (ms)", format="%.1f")})

    st.subheader("Latest alerts")
    al = api.alerts(limit=8)
    if al:
        a = pd.DataFrame(al)[["created_at", "transaction_id", "amount", "fraud_probability"]]
        st.dataframe(a, hide_index=True, width="stretch")
    else:
        st.caption("No high-risk transactions yet.")
    st.caption("A High-risk prediction is an alert for review, not confirmed fraud.")


def render():
    st.title("Fraud monitoring")
    st.caption("Live operational view · refreshes every 3 seconds")
    _live()
