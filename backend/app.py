from fastapi import FastAPI
from pydantic import BaseModel

import pandas as pd
import numpy as np

from xgboost import XGBRegressor

app = FastAPI(
    title="DemandCast AI",
    version="1.0"
)

print("\nLoading dataset...")

df = pd.read_csv("processed/featured_data.csv")

features = [
    'day',
    'month',
    'year',
    'week',
    'weekday',
    'lag_7',
    'lag_28',
    'rolling_mean_7',
    'rolling_std_7'
]

target = 'sales'

X = df[features]
y = df[target]

print("Training XGBoost model...")

model = XGBRegressor(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=6,
    random_state=42
)

model.fit(X, y)

print("Model Ready!")

class ForecastRequest(BaseModel):

    day: int
    month: int
    year: int
    week: int
    weekday: int

    lag_7: float
    lag_28: float

    rolling_mean_7: float
    rolling_std_7: float

@app.get("/")
def home():

    return {
        "message": "DemandCast AI API Running"
    }

@app.get("/health")
def health_check():

    return {
        "status": "healthy"
    }

@app.get("/model-info")
def model_info():

    return {
        "model": "XGBoost Demand Forecasting",
        "features": features
    }

@app.post("/forecast")
def forecast(data: ForecastRequest):

    input_data = np.array([[
        data.day,
        data.month,
        data.year,
        data.week,
        data.weekday,
        data.lag_7,
        data.lag_28,
        data.rolling_mean_7,
        data.rolling_std_7
    ]])

    prediction = model.predict(input_data)[0]

    return {
        "predicted_sales": round(float(prediction), 2)
    }