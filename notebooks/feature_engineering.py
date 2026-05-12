import pandas as pd
import numpy as np

print("\n========== FEATURE ENGINEERING ==========\n")



calendar = pd.read_csv("data/raw/calendar.csv")
sales = pd.read_csv("data/raw/sales_train_validation.csv")
prices = pd.read_csv("data/raw/sell_prices.csv")

print("Datasets loaded successfully!\n")



sales_sample = sales.head(5)

print("Using sample products:")
print(sales_sample[['id']])



sales_long = sales_sample.melt(
    id_vars=[
        'id',
        'item_id',
        'dept_id',
        'cat_id',
        'store_id',
        'state_id'
    ],
    var_name='d',
    value_name='sales'
)

print("\nLong format created!")
print(sales_long.head())



df = sales_long.merge(calendar, on='d', how='left')

print("\nMerged with calendar!")
print(df.head())



df['date'] = pd.to_datetime(df['date'])



df['day'] = df['date'].dt.day
df['month'] = df['date'].dt.month
df['year'] = df['date'].dt.year
df['week'] = df['date'].dt.isocalendar().week.astype(int)
df['weekday'] = df['date'].dt.weekday

print("\nDate features added!")



df['lag_7'] = df.groupby('id')['sales'].shift(7)
df['lag_28'] = df.groupby('id')['sales'].shift(28)

print("Lag features added!")



df['rolling_mean_7'] = (
    df.groupby('id')['sales']
    .transform(lambda x: x.shift(7).rolling(7).mean())
)

df['rolling_std_7'] = (
    df.groupby('id')['sales']
    .transform(lambda x: x.shift(7).rolling(7).std())
)

print("Rolling features added!")



df.fillna(0, inplace=True)



print("\n========== FINAL FEATURED DATA ==========\n")

print(df.head())

print("\nShape:", df.shape)



df.to_csv("processed/featured_data.csv", index=False)

print("\nfeatured_data.csv saved successfully!")