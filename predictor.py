from statsmodels.tsa.arima.model import ARIMA
import pandas as pd

def predict_nav(df, days=30):

    series = df.set_index("date")["nav"]

    model = ARIMA(series, order=(5,1,0))
    model_fit = model.fit()

    forecast = model_fit.forecast(steps=days)

    future_dates = pd.date_range(
        start=series.index[-1] + pd.Timedelta(days=1),
        periods=days,
        freq="B"
    )

    pred_df = pd.DataFrame({
        "date": future_dates,
        "predicted_nav": forecast.values
    })

    return pred_df