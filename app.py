import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np

from data_loader import fetch_nav_data
from analytics import calculate_cagr, best_worst_day
from predictor import predict_nav


# ---------------- SCHEME DICTIONARY ----------------

schemes = {
"ABSL Small Cap Growth": "119551",
"AdityaBSL Tax Relief 96 Growth": "100119",
"Axis Small Cap Growth": "125354",
"Baroda BNP Paribas Balanced Advantage Fund Reg Gr": "122639",
"BNP PARIBAS DYNAMIC EQUITY FUND REGULAR GROWTH": "120503",
"DSP DyAssetAllo Growth": "103381",
"DSP Dynamic Asset Allocation Reg Growth": "125853",
"DSP EqOpport Growth": "100168",
"DSP Large & Mid Cap Reg Growth": "118834",
"Edelweiss Arbitrage Growth": "118551",
"Edelweiss Mid Cap Growth": "119189",
"Edelweiss MidCap Reg Gr": "110368",
"ICICI Pru Banking and Fin Services Gr": "120586",
"ICICI Pru Short Term Gr": "100313",
"ICICI Pru Small Cap Gr": "120503",
"ICICI PruBank&FinSer Growth": "111746",
"ICICI PruShortTerm Growth": "100313",
"Kotak Bluechip - RP Growth": "120186",
"Kotak Medium Term Growth": "101494",
"L&T Emerging Opp SII (Dividend)": "101564",
"Nippon India Growth Fund Gr Gr": "100375",
"NIPPON INDIA Growth Growth": "100375",
"PGIM India ELSS Tax Saver Reg Gr": "118989",
"PRINCIPAL BAL ADV FUNDGrowth": "120633",
"Principal EmergBluec Growth": "118834",
"SBI Blue Chip Growth": "103504",
"SBI Blue Chip Reg Gr": "103504",
"SBI Flexi Cap Fund - Regular Plan - Growth": "119551",
"SBI Flexi Cap Reg Gr": "103504",
"SBI Technology Opportunities Reg Gr": "119551",
"Sundaram Global Adv Growth": "100568",
"Sundaram Balanced Advantage Fund Gr": "126478",
"Sundaram Global Brand Fund Gr": "101554",
"Sundaram Large and MidCap Gr": "100660",
"Tata Arbitrage Fund-Regular Plan-Growth": "103024",
"Tata Flexi Cap Fund - Regular Plan - Growth": "119551",
"Tata Flexi Cap Reg Gr": "103024",
"Tata Value S1 Growth": "112218"
}

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="Mutual Fund NAV Intelligence",
    layout="wide"
)

st.title("Mutual Fund NAV Intelligence Dashboard")

# ---------------- SIDEBAR ----------------

st.sidebar.header("Dashboard Controls")

selected_scheme = st.sidebar.selectbox(
    "Select Scheme",
    list(schemes.keys())
)

years = st.sidebar.selectbox(
    "Select Investment Period (Years)",
    list(range(1,20))
)

scheme_code = schemes[selected_scheme]

# ---------------- FETCH FULL NAV DATA ----------------

df_full = fetch_nav_data(scheme_code)

# ---------------- TRAINING DATA (UPTO 3 MARCH 2026) ----------------

train_df = fetch_nav_data(
    scheme_code,
    end_date="2026-03-03"
)

# ---------------- CAGR ----------------

cagr = calculate_cagr(df_full, years)

st.metric(
    f"{years} Year CAGR",
    f"{cagr}%"
)

# ---------------- BEST / WORST SIP DAY ----------------

best_day, worst_day, top5 = best_worst_day(df_full, years)

col1, col2 = st.columns(2)

col1.metric(
    "Best SIP Day of Month",
    f"{best_day}th"
)

col2.metric(
    "Worst SIP Day of Month",
    f"{worst_day}th"
)

# ---------------- TOP 5 SIP DAYS ----------------

st.subheader("Top 5 SIP Dates (Priority Order)")

top5_table = top5.reset_index()
top5_table.columns = ["Day of Month","Average Return"]

st.table(top5_table)

# ---------------- NAV PREDICTION ----------------

pred_df = predict_nav(train_df, 30)

# ---------------- COMPARISON WITH ACTUAL NAV ----------------

comparison = pd.merge(
    pred_df,
    df_full[["date","nav"]],
    on="date",
    how="left"
)

comparison["difference"] = comparison["nav"] - comparison["predicted_nav"]

comparison["percent_error"] = (
    abs(comparison["difference"] / comparison["nav"]) * 100
)

# ---------------- NAV GRAPH ----------------

st.subheader("NAV History + 30 Day Prediction")

fig = go.Figure()

fig.add_trace(
    go.Scatter(
        x=df_full["date"],
        y=df_full["nav"],
        name="Historical NAV"
    )
)

fig.add_trace(
    go.Scatter(
        x=pred_df["date"],
        y=pred_df["predicted_nav"],
        name="Predicted NAV",
        line=dict(dash="dash")
    )
)

fig.update_layout(
    height=500,
    xaxis_title="Date",
    yaxis_title="NAV"
)

st.plotly_chart(fig, use_container_width=True)

# ---------------- PREDICTION TABLE ----------------

st.subheader("Prediction vs Actual NAV")

st.dataframe(comparison)

# ---------------- ERROR METRICS ----------------

valid = comparison.dropna()

if len(valid) > 0:

    mae = mean_absolute_error(
        valid["nav"],
        valid["predicted_nav"]
    )

    rmse = np.sqrt(
        mean_squared_error(
            valid["nav"],
            valid["predicted_nav"]
        )
    )

    col1, col2 = st.columns(2)

    col1.metric("MAE", round(mae,2))
    col2.metric("RMSE", round(rmse,2))