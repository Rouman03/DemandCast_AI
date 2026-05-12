import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error

from xgboost import XGBRegressor

import matplotlib.pyplot as plt

print("\n========== XGBOOST DEMAND FORECASTING ==========\n")


df = pd.read_csv("processed/featured_data.csv")

print("Dataset Loaded Successfully!\n")

print(df.head())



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

print("\nTrain Shape:", X_train.shape)
print("Test Shape:", X_test.shape)



model = XGBRegressor(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=6,
    random_state=42
)

print("\nTraining XGBoost model...\n")

model.fit(X_train, y_train)

print("Model trained successfully!")



predictions = model.predict(X_test)



mae = mean_absolute_error(y_test, predictions)

rmse = np.sqrt(mean_squared_error(y_test, predictions))

wmape = (
    np.sum(np.abs(y_test - predictions))
    / np.sum(np.abs(y_test))
) * 100

print("\n========== MODEL PERFORMANCE ==========\n")

print(f"MAE   : {mae:.4f}")
print(f"RMSE  : {rmse:.4f}")
print(f"WMAPE : {wmape:.2f}%")



importance = model.feature_importances_

feature_importance = pd.DataFrame({
    'Feature': features,
    'Importance': importance
})

feature_importance = feature_importance.sort_values(
    by='Importance',
    ascending=False
)

print("\n========== FEATURE IMPORTANCE ==========\n")

print(feature_importance)



plt.figure(figsize=(10,5))

plt.bar(
    feature_importance['Feature'],
    feature_importance['Importance']
)

plt.title("XGBoost Feature Importance")

plt.xticks(rotation=45)

plt.tight_layout()

plt.savefig("processed/xgboost_feature_importance.png")

print("\nFeature importance graph saved!")



results = pd.DataFrame({
    'Actual': y_test.values,
    'Predicted': predictions
})

results.to_csv(
    "processed/xgboost_predictions.csv",
    index=False
)

print("\nPredictions saved successfully!")

print("\n========== XGBOOST PIPELINE COMPLETED ==========\n")