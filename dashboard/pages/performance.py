"""Screen 4 - OFFLINE model evaluation, clearly separated from live monitoring."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard import api_client as api


def render():
    st.title("Model performance")
    try:
        perf, info = api.model_performance(), api.model_info()
    except api.ApiError as e:
        st.error(f"No evaluation report available: {e}")
        return

    st.caption(f"Model **{perf['model_name']}** · version **{perf['model_version']}** · trained {perf['trained_at'][:19]} UTC")
    tab_off, tab_live = st.tabs(["Offline evaluation (held-out test set)", "Live (simulation)"])

    with tab_off:
        t, v = perf["test"], perf["validation"]
        st.markdown(f"Chronological split · train {perf['split']['train']:,} / validation {perf['split']['val']:,} / "
                    f"test {perf['split']['test']:,} · frauds in test: **{perf['split']['fraud']['test']}**")
        c = st.columns(5)
        c[0].metric("Precision", f"{t['precision']:.3f}", f"val {v['precision']:.3f}", delta_color="off")
        c[1].metric("Recall", f"{t['recall']:.3f}", f"val {v['recall']:.3f}", delta_color="off")
        c[2].metric("F1", f"{t['f1']:.3f}", f"val {v['f1']:.3f}", delta_color="off")
        c[3].metric("PR-AUC", f"{t['pr_auc']:.3f}", f"val {v['pr_auc']:.3f}", delta_color="off")
        c[4].metric("Decision threshold", f"{t['threshold']:.3f}", help="Chosen on validation data (max F1).")
        st.caption(f"Risk bands: Medium ≥ {perf['thresholds']['medium']:.3f}, High (= Fraud) ≥ {perf['thresholds']['decision']:.3f}")

        l, r = st.columns(2)
        with l:
            st.subheader("Confusion matrix (test)")
            cm = t["confusion_matrix"]
            z = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
            fig = px.imshow(z, text_auto=True, x=["Pred. legit", "Pred. fraud"], y=["Actual legit", "Actual fraud"],
                            color_continuous_scale="Blues", aspect="auto")
            fig.update_layout(height=340, margin=dict(l=0, r=0, t=10, b=0), coloraxis_showscale=False)
            st.plotly_chart(fig, width="stretch")
        with r:
            st.subheader("Precision-recall curve (test)")
            pr = perf["test_pr_curve"]
            fig = go.Figure(go.Scatter(x=pr["recall"], y=pr["precision"], mode="lines", name="PR curve"))
            fig.add_trace(go.Scatter(x=[t["recall"]], y=[t["precision"]], mode="markers", name="Operating point",
                                     marker=dict(size=12, color="#d64545")))
            fig.update_layout(height=340, margin=dict(l=0, r=0, t=10, b=0), xaxis_title="Recall",
                              yaxis_title="Precision", yaxis_range=[0, 1.02])
            st.plotly_chart(fig, width="stretch")

        st.subheader("Candidate comparison (validation PR-AUC)")
        st.dataframe(pd.DataFrame(perf["candidates"]), hide_index=True, width="stretch")
        st.caption("The test set was used once, after the model and threshold were frozen. "
                   "With very few frauds in the test split, these numbers carry wide uncertainty.")

    with tab_live:
        try:
            lp = api.metrics()["live_performance"]
        except api.ApiError as e:
            st.error(str(e))
            return
        st.caption("Computed from stored predictions versus simulator-reported labels. "
                   "In production these labels would arrive late (chargebacks, analyst review).")
        if not lp["labelled"]:
            st.info("No labelled live transactions yet.")
        else:
            f = lambda x: "n/a" if x is None else f"{x:.3f}"
            c = st.columns(4)
            c[0].metric("Labelled transactions", f"{lp['labelled']:,}")
            c[1].metric("Live precision", f(lp["precision"]))
            c[2].metric("Live recall", f(lp["recall"]))
            c[3].metric("Live F1", f(lp["f1"]))
            st.write({k: lp[k] for k in ("tp", "fp", "fn", "tn")})
