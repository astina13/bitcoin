import requests, pandas as pd
from datetime import timedelta
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

_API = "https://api.coingecko.com/api/v3/coins/bitcoin/market_chart"
_PARAMS = {"vs_currency": "usd", "days": "365", "interval": "daily"}

def _download() -> pd.DataFrame:
    r = requests.get(_API, params=_PARAMS, timeout=10)
    r.raise_for_status()
    df = pd.DataFrame(r.json()["prices"], columns=["ts", "price"])
    df["date"] = pd.to_datetime(df["ts"], unit="ms", utc=True).dt.normalize()
    return df[["date", "price"]]

def _train():
    df = _download()
    df["day_idx"] = (df["date"] - df["date"].min()).dt.days
    X = df["day_idx"].values.reshape(-1, 1)  
    y = df["price"].values
    model = LinearRegression().fit(X, y)
    mae   = mean_absolute_error(y, model.predict(X))
    return model, df.iloc[-1], mae

_MODEL, _LAST, _MAE = _train()

def predict_next():
    next_idx  = _LAST["day_idx"] + 1
    price     = _MODEL.predict([[next_idx]])[0]
    tomorrow  = _LAST["date"] + timedelta(days=1)
    return {
        "date": tomorrow.date().isoformat(),
        "pred_price": round(price, 2),
        "mae": round(_MAE, 2)
    }
