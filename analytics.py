import pandas as pd
import numpy as np

def calculate_cagr(df, years):

    df = df.sort_values("date")

    end_date = df["date"].max()
    start_date = end_date - pd.DateOffset(years=years)

    df_period = df[df["date"] >= start_date]

    start_nav = df_period.iloc[0]["nav"]
    end_nav = df_period.iloc[-1]["nav"]

    cagr = ((end_nav / start_nav) ** (1 / years) - 1) * 100

    return round(cagr,2)


def best_worst_day(df, years):

    end_date = df["date"].max()
    start_date = end_date - pd.DateOffset(years=years)

    df = df[df["date"] >= start_date].copy()

    df["future_nav"] = df["nav"].shift(-252)
    df["forward_return"] = (df["future_nav"] - df["nav"]) / df["nav"]

    df["day"] = df["date"].dt.day

    grouped = df.groupby("day")["forward_return"].mean()

    best_day = grouped.idxmax()
    worst_day = grouped.idxmin()

    top5 = grouped.sort_values(ascending=False).head(5)

    return best_day, worst_day, top5