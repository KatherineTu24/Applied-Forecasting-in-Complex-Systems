import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from statsmodels.graphics.tsaplots import plot_acf


# forecast plot
df = pd.read_csv("data/test_best_ensemble_predictions.csv")

df["t"] = df["d"].str.replace("d_", "", regex=False).astype(int)

agg = (
    df.groupby("t", as_index=False)
      .agg(
          actual=("sales", "sum"),
          predicted=("ensemble_pred", "sum")))

sns.set_theme(style="whitegrid", context="talk")

plt.figure(figsize=(11, 4))
sns.lineplot(data=agg, x="t", y="actual", label="Actual", linewidth=2.5)
sns.lineplot(
    data=agg, x="t", y="predicted",
    label="Ensemble Forecast",
    linewidth=2.5,
    linestyle="--")

plt.xlabel("Date")
plt.ylabel("Total Daily Sales")
plt.title("Aggregated Actual vs Ensemble Forecast on the Test Set")
plt.legend()
plt.tight_layout()
plt.show()


# forecast errors
df["forecast_error"] = df["sales"] - df["ensemble_pred"]

sns.set_theme(style="whitegrid", context="talk")

plt.figure(figsize=(10, 4))
sns.scatterplot(
    data=df,
    x="t",
    y="forecast_error",
    color="steelblue",
    alpha=0.25,
    s=15,
    edgecolor=None)

plt.axhline(0, linestyle="--")
plt.xlabel("Time Index")
plt.ylabel("Forecast Error")
plt.title("Forecast Errors Over Time")
plt.tight_layout()
plt.show()


# ACF of forecast errors
err_ts = (
    df.groupby("t", as_index=False)
      .agg(mean_error=("forecast_error", "mean")))

error_series = err_ts["mean_error"].dropna()

max_lags = min(20, len(error_series) - 1)

plt.figure(figsize=(8, 4))
plot_acf(
    error_series,
    lags=max_lags,
    zero=False)

plt.title("ACF of Mean Forecast Errors")
plt.tight_layout()
plt.show()
