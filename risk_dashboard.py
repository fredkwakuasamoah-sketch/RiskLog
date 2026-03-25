import streamlit as st
import pandas as pd
import plotly.express as px
from streamlit_autorefresh import st_autorefresh
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import datetime

# ---------------- AUTO REFRESH ----------------
st_autorefresh(interval=60000, key="refresh")

# ---------------- PAGE ----------------
st.set_page_config(layout="wide")
st.title("📊 Enterprise Risk Dashboard")

# ---------------- LOAD DATA ----------------
df = pd.read_excel("RAID_log.xlsx")
df.columns = df.columns.str.strip()

# ---------------- FIND COLUMNS ----------------
def find_col(keys):
    for col in df.columns:
        for k in keys:
            if k in col.lower():
                return col
    return None

rating_col = find_col(["risk rating"])
status_col = find_col(["status"])
desc_col = find_col(["risk description"])
area_col = find_col(["area"])
date_col = find_col(["date"])
prob_col = find_col(["probability"])
impact_col = find_col(["impact"])

# ---------------- KPI ----------------
total = len(df)
high = df[df[rating_col] == "High"].shape[0] if rating_col else 0

col1, col2, col3 = st.columns(3)
col1.metric("Total Risks", total)
col2.metric("High Risks", high)
col3.metric("High %", f"{round((high/total)*100,1) if total else 0}%")

st.markdown("---")

# ---------------- EXECUTIVE INSIGHTS ----------------
st.subheader("🧠 Executive Summary")

if total > 0:
    st.info(f"{round((high/total)*100,1)}% of risks are HIGH severity")

if area_col:
    top_area = df[area_col].value_counts().idxmax()
    st.write(f"Highest risk area: **{top_area}**")

st.markdown("---")

# ---------------- ESCALATION ----------------
st.subheader("🚨 Escalation")

if rating_col:
    critical = df[df[rating_col] == "High"]
    if not critical.empty:
        st.error(f"{len(critical)} high risks require escalation!")
    else:
        st.success("No critical risks")

st.markdown("---")

# ---------------- DRILL DOWN ----------------
st.subheader("🔍 Drill Down")

if area_col:
    selected = st.selectbox("Select Area", df[area_col].unique())
    filtered = df[df[area_col] == selected]

    if desc_col and rating_col and status_col:
        st.dataframe(filtered[[desc_col, rating_col, status_col]])
else:
    st.warning("Area column missing")

st.markdown("---")

# ---------------- CHARTS ----------------
st.subheader("📊 Dashboard Visuals")

col1, col2 = st.columns(2)

# PIE CHART
with col1:
    if rating_col:
        fig1 = px.pie(
            df,
            names=rating_col,
            hole=0.6,
            color=rating_col,
            color_discrete_map={
                "High": "#E74C3C",
                "Medium": "#F4C542",
                "Low": "#4CAF50"
            }
        )
        st.plotly_chart(fig1, use_container_width=True)
    else:
        st.warning("Risk Rating column missing")

# BAR CHART
with col2:
    if area_col and rating_col:
        fig2 = px.histogram(
            df,
            x=area_col,
            color=rating_col,
            barmode="stack",
            color_discrete_map={
                "High": "#E74C3C",
                "Medium": "#F4C542",
                "Low": "#4CAF50"
            }
        )
        st.plotly_chart(fig2, use_container_width=True)
    else:
        st.warning("Area or Rating column missing")

# ---------------- HEATMAP ----------------
st.markdown("### 🔥 Risk Heatmap")

if prob_col and impact_col and desc_col:
    heatmap = df.pivot_table(
        index=impact_col,
        columns=prob_col,
        values=desc_col,
        aggfunc="count"
    )

    fig3 = px.imshow(
        heatmap,
        text_auto=True,
        color_continuous_scale=[
            "#4CAF50", "#F4C542", "#E67E22", "#E74C3C"
        ]
    )

    st.plotly_chart(fig3, use_container_width=True)
else:
    st.warning("Heatmap columns missing")

# ---------------- TREND ----------------
st.markdown("### 📈 Trend")

if date_col:
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df["Month"] = df[date_col].dt.strftime("%Y-%m")

    trend = df.groupby("Month").size().reset_index(name="Count")

    fig4 = px.line(trend, x="Month", y="Count")
    st.plotly_chart(fig4, use_container_width=True)
else:
    st.warning("Date column missing")

st.markdown("---")

# ---------------- AI ----------------
st.subheader("🤖 AI Prediction")

if rating_col and status_col:
    ml_df = df.dropna(subset=[rating_col, status_col])

    if not ml_df.empty:
        encoder = LabelEncoder()
        ml_df["encoded"] = encoder.fit_transform(ml_df[rating_col])

        X = ml_df[["encoded"]]
        y = ml_df[status_col]

        model = RandomForestClassifier()
        model.fit(X, y)

        ml_df["Prediction"] = model.predict(X)

        if desc_col:
            st.dataframe(ml_df[[desc_col, rating_col, status_col, "Prediction"]])
else:
    st.warning("AI columns missing")

# ---------------- DOWNLOAD ----------------
st.subheader("📥 Download Report")

csv = df.to_csv(index=False)

st.download_button(
    "Download CSV",
    csv,
    "risk_report.csv",
    "text/csv"
)

# ---------------- FOOTER ----------------
st.caption(f"Last updated: {datetime.datetime.now()}")

# ---------------- DEBUG (OPTIONAL) ----------------
# st.write(df.columns)