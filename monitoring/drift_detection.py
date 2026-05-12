import pandas as pd
import numpy as np

import matplotlib.pyplot as plt

print("\n========== DRIFT DETECTION ==========\n")

df = pd.read_csv("processed/xgboost_predictions.csv")

actual = df['Actual']
predicted = df['Predicted']

error = np.abs(actual - predicted)

drift_threshold = np.mean(error) + 2 * np.std(error)

print(f"Drift Threshold: {drift_threshold:.4f}")

drift_points = error[error > drift_threshold]

print(f"Drift Points Detected: {len(drift_points)}")

plt.figure(figsize=(12,5))

plt.plot(
    error.values,
    label='Forecast Error'
)

plt.axhline(
    y=drift_threshold,
    linestyle='--',
    label='Drift Threshold'
)

plt.title("Forecast Drift Detection")

plt.xlabel("Predictions")

plt.ylabel("Error")

plt.legend()

plt.tight_layout()

plt.savefig("processed/drift_detection.png")

print("\nDrift detection graph saved!")

print("\n========== DRIFT ANALYSIS COMPLETED ==========\n")