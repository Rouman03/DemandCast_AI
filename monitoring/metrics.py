import pandas as pd
import numpy as np

from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error

print("\n========== FORECAST MONITORING ==========\n")

df = pd.read_csv("processed/xgboost_predictions.csv")

print("Prediction data loaded!\n")

actual = df['Actual']
predicted = df['Predicted']

mae = mean_absolute_error(actual, predicted)

rmse = np.sqrt(
    mean_squared_error(actual, predicted)
)

wmape = (
    np.sum(np.abs(actual - predicted))
    / np.sum(np.abs(actual))
) * 100

accuracy = 100 - wmape

print("========== MONITORING METRICS ==========\n")

print(f"MAE      : {mae:.4f}")
print(f"RMSE     : {rmse:.4f}")
print(f"WMAPE    : {wmape:.2f}%")
print(f"Accuracy : {accuracy:.2f}%")

if wmape > 25:

    print("\nWARNING: Forecast drift detected!")

else:

    print("\nForecast system stable!")

print("\n========== MONITORING COMPLETED ==========\n")