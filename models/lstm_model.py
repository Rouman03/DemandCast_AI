import pandas as pd
import numpy as np

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error

import torch
import torch.nn as nn

import matplotlib.pyplot as plt

print("\n========== LSTM DEMAND FORECASTING ==========\n")

df = pd.read_csv("processed/featured_data.csv")

print("Dataset Loaded Successfully!")

sales_data = df['sales'].values.reshape(-1, 1)

scaler = MinMaxScaler()

scaled_data = scaler.fit_transform(sales_data)

print("\nData Scaled Successfully!")

sequence_length = 30

X = []
y = []

for i in range(sequence_length, len(scaled_data)):

    X.append(scaled_data[i-sequence_length:i, 0])

    y.append(scaled_data[i, 0])

X = np.array(X)
y = np.array(y)

X = np.reshape(
    X,
    (X.shape[0], X.shape[1], 1)
)

print("\nSequence Shape:", X.shape)

split = int(0.8 * len(X))

X_train = X[:split]
X_test = X[split:]

y_train = y[:split]
y_test = y[split:]

X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)

y_train = torch.tensor(y_train, dtype=torch.float32)
y_test = torch.tensor(y_test, dtype=torch.float32)

class LSTMModel(nn.Module):

    def __init__(self):

        super(LSTMModel, self).__init__()

        self.lstm = nn.LSTM(
            input_size=1,
            hidden_size=64,
            num_layers=2,
            batch_first=True
        )

        self.fc = nn.Linear(64, 1)

    def forward(self, x):

        out, _ = self.lstm(x)

        out = out[:, -1, :]

        out = self.fc(out)

        return out

model = LSTMModel()

print("\nLSTM Model Created!")

criterion = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

epochs = 10

print("\nTraining LSTM model...\n")

for epoch in range(epochs):

    outputs = model(X_train)

    loss = criterion(
        outputs.squeeze(),
        y_train
    )

    optimizer.zero_grad()

    loss.backward()

    optimizer.step()

    print(
        f"Epoch [{epoch+1}/{epochs}], "
        f"Loss: {loss.item():.6f}"
    )

print("\nTraining Completed!")

with torch.no_grad():

    predictions = model(X_test).squeeze().detach().cpu().numpy()

predictions = scaler.inverse_transform(
    predictions.reshape(-1, 1)
)

y_test_actual = scaler.inverse_transform(
    y_test.detach().cpu().numpy().reshape(-1, 1)
)

mae = mean_absolute_error(
    y_test_actual,
    predictions
)

rmse = np.sqrt(
    mean_squared_error(
        y_test_actual,
        predictions
    )
)

wmape = (
    np.sum(np.abs(y_test_actual - predictions))
    / np.sum(np.abs(y_test_actual))
) * 100

print("\n========== MODEL PERFORMANCE ==========\n")

print(f"MAE   : {mae:.4f}")
print(f"RMSE  : {rmse:.4f}")
print(f"WMAPE : {wmape:.2f}%")

plt.figure(figsize=(12,5))

plt.plot(
    y_test_actual[:200],
    label='Actual'
)

plt.plot(
    predictions[:200],
    label='Predicted'
)

plt.title("LSTM Demand Forecasting")

plt.xlabel("Time")

plt.ylabel("Sales")

plt.legend()

plt.tight_layout()

plt.savefig("processed/lstm_forecast.png")

print("\nForecast graph saved!")

results = pd.DataFrame({
    'Actual': y_test_actual.flatten(),
    'Predicted': predictions.flatten()
})

results.to_csv(
    "processed/lstm_predictions.csv",
    index=False
)

print("\nPredictions saved!")

print("\n========== LSTM PIPELINE COMPLETED ==========\n")