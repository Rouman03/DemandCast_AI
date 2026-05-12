import pandas as pd
import numpy as np

import lightning.pytorch as pl

from pytorch_forecasting import TimeSeriesDataSet
from pytorch_forecasting import TemporalFusionTransformer
from pytorch_forecasting.metrics import QuantileLoss

from lightning.pytorch.callbacks import EarlyStopping
from lightning.pytorch.callbacks import LearningRateMonitor

import matplotlib.pyplot as plt

print("\n========== TEMPORAL FUSION TRANSFORMER ==========\n")

df = pd.read_csv("processed/featured_data.csv")

print("Dataset Loaded Successfully!")

df = df.head(5000)

df["time_idx"] = np.arange(len(df))

df["group"] = "group_1"
df["group"] = df["group"].astype(str)

df["month"] = df["month"].astype(str)
df["weekday"] = df["weekday"].astype(str)

max_prediction_length = 7
max_encoder_length = 30

training = TimeSeriesDataSet(
    df,
    time_idx="time_idx",
    target="sales",
    group_ids=["group"],

    min_encoder_length=max_encoder_length,
    max_encoder_length=max_encoder_length,

    min_prediction_length=max_prediction_length,
    max_prediction_length=max_prediction_length,

    static_categoricals=["group"],

    time_varying_known_categoricals=[
        "month",
        "weekday"
    ],

    time_varying_known_reals=[
        "time_idx",
        "day",
        "week"
    ],

    time_varying_unknown_reals=[
        "sales",
        "lag_7",
        "lag_28",
        "rolling_mean_7",
        "rolling_std_7"
    ],

    target_normalizer=None,

    add_relative_time_idx=True,
    add_target_scales=True,
    add_encoder_length=True,
)

train_dataloader = training.to_dataloader(
    train=True,
    batch_size=64,
    num_workers=0
)

validation_dataloader = training.to_dataloader(
    train=False,
    batch_size=64,
    num_workers=0
)

early_stop_callback = EarlyStopping(
    monitor="val_loss",
    min_delta=1e-4,
    patience=3,
    verbose=False,
    mode="min"
)

lr_logger = LearningRateMonitor()

trainer = pl.Trainer(
    max_epochs=5,
    accelerator="cpu",
    gradient_clip_val=0.1,
    callbacks=[
        lr_logger,
        early_stop_callback
    ]
)

tft = TemporalFusionTransformer.from_dataset(
    training,
    learning_rate=0.03,
    hidden_size=16,
    attention_head_size=1,
    dropout=0.1,
    hidden_continuous_size=8,
    loss=QuantileLoss(),
    log_interval=10,
    reduce_on_plateau_patience=2
)

print("\nTraining TFT model...\n")

trainer.fit(
    tft,
    train_dataloaders=train_dataloader,
    val_dataloaders=validation_dataloader
)

print("\nTraining Completed!")

raw_predictions = tft.predict(
    validation_dataloader,
    mode="raw"
)

predictions = tft.predict(
    validation_dataloader
)

predictions_np = predictions.numpy().flatten()

plt.figure(figsize=(12,5))

plt.plot(
    predictions_np[:200]
)

plt.title("TFT Forecast Predictions")

plt.xlabel("Time")

plt.ylabel("Predicted Sales")

plt.tight_layout()

plt.savefig("processed/tft_forecast.png")

print("\nForecast graph saved!")

pred_df = pd.DataFrame({
    "Predicted_Sales": predictions_np
})

pred_df.to_csv(
    "processed/tft_predictions.csv",
    index=False
)

print("\nPredictions saved!")

print("\n========== TFT PIPELINE COMPLETED ==========\n")