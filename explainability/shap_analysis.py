import pandas as pd
import shap
import matplotlib.pyplot as plt

from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split

print("\n========== SHAP EXPLAINABILITY ==========\n")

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

model = XGBRegressor(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=6,
    random_state=42
)

print("\nTraining XGBoost model for SHAP...\n")

model.fit(X_train, y_train)

print("Model trained successfully!")

print("\nGenerating SHAP values...\n")

explainer = shap.Explainer(model)

shap_values = explainer(X_test)

print("SHAP values generated!")

plt.figure()

shap.plots.bar(
    shap_values,
    show=False
)

plt.tight_layout()

plt.savefig("processed/shap_feature_importance.png")

print("\nSHAP feature importance graph saved!")

plt.figure()

shap.summary_plot(
    shap_values,
    X_test,
    show=False
)

plt.tight_layout()

plt.savefig("processed/shap_summary.png")

print("\nSHAP summary plot saved!")

print("\n========== SHAP ANALYSIS COMPLETED ==========\n")