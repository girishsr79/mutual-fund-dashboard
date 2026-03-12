import requests
import pandas as pd

def fetch_nav_data(scheme_code, end_date=None):

    url = f"https://api.mfapi.in/mf/{scheme_code}"
    response = requests.get(url)
    data = response.json()

    df = pd.DataFrame(data["data"])

    df["date"] = pd.to_datetime(df["date"], format="%d-%m-%Y")
    df["nav"] = df["nav"].astype(float)

    df = df.sort_values("date")

    df = df[df["date"] >= "2007-01-01"]

    if end_date:
        df = df[df["date"] <= pd.to_datetime(end_date)]

    return df