"""
Lightweight Streamlit Dashboard — Crypto Trader Sentiment Analysis
Run: streamlit run dashboard.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib

st.set_page_config(page_title="Trader Sentiment Dashboard", layout="wide")
st.title("Crypto Trader Sentiment & Performance Dashboard")

# ── Load data ──────────────────────────────────────────────────
@st.cache_data
def load_data():
    daily = pd.read_csv("daily_metrics.csv")
    archetypes = pd.read_csv("trader_archetypes.csv")
    return daily, archetypes

daily, archetypes = load_data()

# ── Sidebar filters ───────────────────────────────────────────
st.sidebar.header("Filters")
sentiments = st.sidebar.multiselect(
    "Sentiment", options=["Fear", "Greed", "Neutral"], default=["Fear", "Greed", "Neutral"]
)
filtered = daily[daily["sentiment"].isin(sentiments)]

# ═══════════════════════════════════════════════════════════════
# Tab layout
# ═══════════════════════════════════════════════════════════════
tab1, tab2, tab3 = st.tabs(["Daily Overview", "Trader Archetypes", "Predictive Model"])

# ── TAB 1: Daily Overview ─────────────────────────────────────
with tab1:
    # KPI row
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Trading Days", f"{len(filtered):,}")
    col2.metric("Total PnL", f"${filtered['total_pnl'].sum():,.0f}")
    col3.metric("Avg Daily PnL", f"${filtered['total_pnl'].mean():,.0f}")
    col4.metric("Win-Day %", f"{(filtered['total_pnl'] > 0).mean() * 100:.1f}%")

    st.subheader("Daily PnL Over Time")
    fig_pnl = px.bar(
        filtered.sort_values("date"),
        x="date", y="total_pnl", color="sentiment",
        color_discrete_map={"Fear": "#e74c3c", "Greed": "#2ecc71", "Neutral": "#95a5a6"},
        labels={"total_pnl": "Daily PnL ($)", "date": "Date"},
    )
    fig_pnl.update_layout(height=400, bargap=0.1)
    st.plotly_chart(fig_pnl, width="stretch")

    # Side-by-side charts
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Trades per Day by Sentiment")
        fig_trades = px.box(
            filtered, x="sentiment", y="num_trades", color="sentiment",
            color_discrete_map={"Fear": "#e74c3c", "Greed": "#2ecc71", "Neutral": "#95a5a6"},
        )
        st.plotly_chart(fig_trades, width="stretch")
    with c2:
        st.subheader("Long/Short Ratio by Sentiment")
        fig_ls = px.box(
            filtered.dropna(subset=["long_short_ratio"]),
            x="sentiment", y="long_short_ratio", color="sentiment",
            color_discrete_map={"Fear": "#e74c3c", "Greed": "#2ecc71", "Neutral": "#95a5a6"},
        )
        fig_ls.add_hline(y=1, line_dash="dash", annotation_text="Balanced")
        st.plotly_chart(fig_ls, width="stretch")

    # Sentiment distribution
    st.subheader("FGI Value Distribution")
    fig_fgi = px.histogram(
        filtered.dropna(subset=["fgi_value"]),
        x="fgi_value", color="sentiment", nbins=30, barmode="overlay",
        color_discrete_map={"Fear": "#e74c3c", "Greed": "#2ecc71", "Neutral": "#95a5a6"},
    )
    st.plotly_chart(fig_fgi, width="stretch")


# ── TAB 2: Trader Archetypes ─────────────────────────────────
with tab2:
    st.subheader("Trader Behavioral Archetypes (K-Means Clustering)")

    # Summary table
    arch_summary = archetypes.groupby("archetype").agg(
        Traders=("Account", "count"),
        Avg_Trades=("total_trades", "mean"),
        Avg_PnL=("total_pnl", "mean"),
        Avg_Win_Rate=("win_rate", "mean"),
        Avg_Size_USD=("avg_size_usd", "mean"),
        Avg_PnL_Vol=("pnl_volatility", "mean"),
    ).round(1)
    st.dataframe(arch_summary, width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Win Rate vs PnL Volatility")
        fig_arch1 = px.scatter(
            archetypes, x="win_rate", y="pnl_volatility",
            color="archetype", size="total_trades",
            hover_data=["Account", "total_pnl"],
            labels={"win_rate": "Win Rate (%)", "pnl_volatility": "PnL Volatility ($)"},
        )
        st.plotly_chart(fig_arch1, width="stretch")
    with c2:
        st.subheader("Trade Volume vs Total PnL")
        fig_arch2 = px.scatter(
            archetypes, x="total_trades", y="total_pnl",
            color="archetype", size="avg_size_usd",
            hover_data=["Account", "win_rate"],
            labels={"total_trades": "Total Trades", "total_pnl": "Total PnL ($)"},
        )
        st.plotly_chart(fig_arch2, width="stretch")

    # Normalized radar-style bar chart
    st.subheader("Normalized Feature Comparison Across Archetypes")
    radar_feats = ["total_trades", "total_pnl", "avg_size_usd", "active_days",
                   "pct_buys", "win_rate", "pnl_volatility"]
    arch_means = archetypes.groupby("archetype")[radar_feats].mean()
    arch_norm = ((arch_means - arch_means.min()) / (arch_means.max() - arch_means.min())).reset_index()
    arch_melt = arch_norm.melt(id_vars="archetype", var_name="Feature", value_name="Normalized Value")
    fig_radar = px.bar(
        arch_melt, x="Feature", y="Normalized Value", color="archetype",
        barmode="group",
    )
    st.plotly_chart(fig_radar, width="stretch")


# ── TAB 3: Predictive Model ──────────────────────────────────
with tab3:
    st.subheader("Next-Day PnL Bucket Predictor (Gradient Boosting)")

    try:
        model = joblib.load("pnl_predictor.pkl")
        model_features = pd.read_csv("model_features.csv")

        st.markdown("""
        The model predicts whether the **next trading day** will be a **Loss**, **Small Win** (0–$5K), 
        or **Big Win** (>$5K) based on lagged PnL, sentiment, and behavioral features.
        """)

        # Feature importance
        feat_imp = pd.Series(model.feature_importances_,
                             index=[c for c in model_features.columns if c not in ["pnl_bucket", "date"]])
        feat_imp = feat_imp.sort_values(ascending=False).head(12)

        fig_imp = px.bar(
            feat_imp.reset_index(), x=0, y="index", orientation="h",
            labels={"index": "Feature", 0: "Importance"},
            title="Top 12 Feature Importances",
        )
        fig_imp.update_layout(yaxis=dict(autorange="reversed"), height=400)
        st.plotly_chart(fig_imp, width="stretch")

        # Interactive what-if predictor
        st.subheader("What-If Predictor")
        st.markdown("Adjust inputs to see the predicted next-day outcome:")

        feature_names = [c for c in model_features.columns if c not in ["pnl_bucket", "date"]]
        input_vals = {}
        cols = st.columns(4)
        for i, feat in enumerate(feature_names[:12]):  # show top 12
            med = float(model_features[feat].median())
            mn = float(model_features[feat].min())
            mx = float(model_features[feat].max())
            with cols[i % 4]:
                input_vals[feat] = st.number_input(feat, value=med, min_value=mn, max_value=mx, step=(mx - mn) / 20)

        # Fill remaining features with median
        for feat in feature_names:
            if feat not in input_vals:
                input_vals[feat] = float(model_features[feat].median())

        if st.button("Predict Next-Day Bucket"):
            X_input = pd.DataFrame([input_vals])[feature_names]
            pred = model.predict(X_input)[0]
            proba = model.predict_proba(X_input)[0]
            classes = model.classes_

            st.success(f"**Predicted Bucket: {pred}**")
            prob_df = pd.DataFrame({"Bucket": classes, "Probability": proba})
            fig_prob = px.bar(prob_df, x="Bucket", y="Probability", color="Bucket",
                              color_discrete_map={"Loss": "#e74c3c", "Small Win": "#f39c12", "Big Win": "#2ecc71"})
            st.plotly_chart(fig_prob, width="stretch")

    except FileNotFoundError:
        st.warning("Model file (pnl_predictor.pkl) not found. Run the notebook first.")

# ── Footer ────────────────────────────────────────────────────
st.divider()
st.caption("Built for internship analysis — Crypto Trader Sentiment & Behavior Study")
