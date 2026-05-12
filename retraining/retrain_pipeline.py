import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

from xgboost import XGBRegressor

print("\n========== AUTOMATED RETRAINING PIPELINE ==========\n")

df = pd.read_csv("processed/featured_data.csv")

print("Dataset Loaded Successfully!")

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

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining new XGBoost model...\n")

model = XGBRegressor(
    n_estimators=150,
    learning_rate=0.05,
    max_depth=7,
    random_state=42
)

model.fit(X_train, y_train)

print("Model retrained successfully!")

predictions = model.predict(X_test)

mae = mean_absolute_error(
    y_test,
    predictions
)

wmape = (
    np.sum(np.abs(y_test - predictions))
    / np.sum(np.abs(y_test))
) * 100

accuracy = 100 - wmape

print("\n========== RETRAINING METRICS ==========\n")

print(f"MAE      : {mae:.4f}")
print(f"WMAPE    : {wmape:.2f}%")
print(f"Accuracy : {accuracy:.2f}%")

if wmape > 20:

    print("\nModel performance degraded!")
    print("Retraining triggered!")

else:

    print("\nForecast performance stable!")

model_path = "saved_models/xgboost_model.pkl"

joblib.dump(model, model_path)

print(f"\nModel saved at: {model_path}")

print("\n========== RETRAINING COMPLETED ==========\n")