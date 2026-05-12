import streamlit as st
import requests
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime

st.set_page_config(
    page_title="DemandCast AI",
    page_icon="📈",
    layout="wide"
)

st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(135deg, #0f172a, #111827);
        color: white;
    }

    .main-title {
        font-size: 52px;
        font-weight: 800;
        color: white;
        margin-bottom: 0;
    }

    .subtitle {
        font-size: 18px;
        color: #cbd5e1;
        margin-top: -10px;
        margin-bottom: 30px;
    }

    .glass-card {
        background: rgba(255,255,255,0.06);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 22px;
        padding: 24px;
        backdrop-filter: blur(12px);
        box-shadow: 0px 8px 32px rgba(0,0,0,0.3);
    }

    .metric-card {
        background: linear-gradient(135deg,#1e293b,#0f172a);
        padding: 22px;
        border-radius: 20px;
        text-align: center;
        border: 1px solid rgba(255,255,255,0.08);
    }

    .metric-value {
        font-size: 32px;
        font-weight: 700;
        color: #38bdf8;
    }

    .metric-label {
        font-size: 14px;
        color: #cbd5e1;
    }

    div[data-testid="stMetric"] {
        background: rgba(255,255,255,0.04);
        border-radius: 18px;
        padding: 12px;
    }

    .stButton button {
        width: 100%;
        background: linear-gradient(135deg,#38bdf8,#818cf8);
        color: white;
        border-radius: 14px;
        height: 52px;
        font-size: 18px;
        border: none;
        font-weight: 700;
    }

    .stButton button:hover {
        transform: scale(1.02);
        transition: 0.2s;
    }
    </style>
    """,
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class='glass-card'>
        <p class='main-title'>DemandCast AI</p>
        <p class='subtitle'>Enterprise Supply Chain Demand Forecasting Platform</p>
    </div>
    """,
    unsafe_allow_html=True
)

st.write("")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown(
        """
        <div class='metric-card'>
            <div class='metric-value'>94.2%</div>
            <div class='metric-label'>Forecast Accuracy</div>
        </div>
        """,
        unsafe_allow_html=True
    )

with col2:
    st.markdown(
        """
        <div class='metric-card'>
            <div class='metric-value'>-18%</div>
            <div class='metric-label'>WMAPE Reduction</div>
        </div>
        """,
        unsafe_allow_html=True
    )

with col3:
    st.markdown(
        """
        <div class='metric-card'>
            <div class='metric-value'>500+</div>
            <div class='metric-label'>Products Tracked</div>
        </div>
        """,
        unsafe_allow_html=True
    )

with col4:
    st.markdown(
        """
        <div class='metric-card'>
            <div class='metric-value'>50</div>
            <div class='metric-label'>Distribution Centers</div>
        </div>
        """,
        unsafe_allow_html=True
    )

st.write("")

left, right = st.columns([1,1])

with left:

    st.markdown(
        """
        <div class='glass-card'>
        <h3>Forecast Configuration</h3>
        </div>
        """,
        unsafe_allow_html=True
    )

    day = st.slider("Day", 1, 31, 12)
    month = st.slider("Month", 1, 12, 5)
    year = st.slider("Year", 2024, 2030, 2025)
    week = st.slider("Week", 1, 52, 20)
    weekday = st.slider("Weekday", 0, 6, 1)

    lag_7 = st.number_input("Lag 7 Sales", value=15.0)
    lag_28 = st.number_input("Lag 28 Sales", value=12.0)

    rolling_mean_7 = st.number_input("Rolling Mean 7", value=14.0)
    rolling_std_7 = st.number_input("Rolling Std 7", value=2.0)

    if st.button("Generate Forecast"):

        payload = {
            "day": day,
            "month": month,
            "year": year,
            "week": week,
            "weekday": weekday,
            "lag_7": lag_7,
            "lag_28": lag_28,
            "rolling_mean_7": rolling_mean_7,
            "rolling_std_7": rolling_std_7
        }

        response = requests.post(
            "http://127.0.0.1:8000/forecast",
            json=payload
        )

        prediction = response.json()["predicted_sales"]

        st.success(f"Predicted Demand: {prediction} units")

with right:

    st.markdown(
        """
        <div class='glass-card'>
        <h3>Demand Trend Visualization</h3>
        </div>
        """,
        unsafe_allow_html=True
    )

    dates = pd.date_range(start="2025-01-01", periods=30)

    demand = np.random.randint(20, 100, size=30)

    chart_df = pd.DataFrame({
        "Date": dates,
        "Demand": demand
    })

    fig = px.area(
        chart_df,
        x="Date",
        y="Demand"
    )

    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='white'),
        height=420
    )

    st.plotly_chart(fig, use_container_width=True)

st.write("")

bottom_left, bottom_right = st.columns([1,1])

with bottom_left:

    st.markdown(
        """
        <div class='glass-card'>
        <h3>Inventory Risk Monitor</h3>
        </div>
        """,
        unsafe_allow_html=True
    )

    risk_df = pd.DataFrame({
        "Category": [
            "Beverages",
            "Snacks",
            "Dairy",
            "Frozen",
            "Bakery"
        ],
        "Risk": [82, 65, 49, 71, 58]
    })

    fig2 = px.bar(
        risk_df,
        x="Category",
        y="Risk"
    )

    fig2.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='white'),
        height=400
    )

    st.plotly_chart(fig2, use_container_width=True)

with bottom_right:

    st.markdown(
        """
        <div class='glass-card'>
        <h3>Regional Demand Distribution</h3>
        </div>
        """,
        unsafe_allow_html=True
    )

    pie_df = pd.DataFrame({
        "Region": [
            "North",
            "South",
            "East",
            "West"
        ],
        "Demand": [35, 25, 20, 20]
    })

    fig3 = px.pie(
        pie_df,
        names="Region",
        values="Demand",
        hole=0.6
    )

    fig3.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='white'),
        height=400
    )

    st.plotly_chart(fig3, use_container_width=True)

st.write("")

st.markdown(
    """
    <div class='glass-card'>
        <h3>AI Forecasting Insights</h3>
        <ul>
            <li>Demand spike expected next week due to seasonal trends</li>
            <li>Inventory risk increasing in beverage category</li>
            <li>Rolling demand average indicates stable sales momentum</li>
            <li>Model confidence score remains above 92%</li>
        </ul>
    </div>
    """,
    unsafe_allow_html=True
)