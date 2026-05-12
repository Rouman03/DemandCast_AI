import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

print("\n========== DEMANDCAST AI ==========\n")
print("Loading datasets...\n")



calendar = pd.read_csv("data/raw/calendar.csv")
sales = pd.read_csv("data/raw/sales_train_validation.csv")
prices = pd.read_csv("data/raw/sell_prices.csv")

print("Datasets Loaded Successfully!\n")



print("Calendar Shape:", calendar.shape)
print("Sales Shape:", sales.shape)
print("Prices Shape:", prices.shape)



print("\n========== CALENDAR DATA ==========\n")
print(calendar.head())

print("\n========== SALES DATA ==========\n")
print(sales.head())

print("\n========== PRICES DATA ==========\n")
print(prices.head())



print("\n========== MISSING VALUES ==========\n")

print("\nCalendar Missing Values:\n")
print(calendar.isnull().sum())

print("\nPrices Missing Values:\n")
print(prices.isnull().sum())



print("\nGenerating sample demand trend graph...")

sample_item = sales.iloc[0, 6:]

plt.figure(figsize=(15,5))

plt.plot(sample_item.values)

plt.title("Sample Product Demand Trend")
plt.xlabel("Days")
plt.ylabel("Sales")

plt.grid(True)

plt.savefig("processed/sample_trend.png")
print("Graph saved in processed folder.")



sales_only = sales.iloc[:, 6:]

print("\n========== SALES STATISTICS ==========\n")

print("Average Daily Sales:", np.mean(sales_only.values))
print("Maximum Daily Sales:", np.max(sales_only.values))
print("Minimum Daily Sales:", np.min(sales_only.values))

print("\n========== EDA COMPLETED ==========\n")