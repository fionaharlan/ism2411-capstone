"""
ISM2411 Capstone — Small-Business Loan Portfolio Analysis
Author: Fiona Harlan
Date: 12/06/2026

Observed Data Issues:
  1. Messy column names: All 11 columns contain spaces and capital letters
  2. Money stored as text: "Loan Amount" and "Profit" are stored as strings with "$" and "," symbols
  3. Negative profit values: "Profit" contains negative amounts representing real money lost on defaults
  4. Unparsed dates & blanks: "Application Date" is stored as text and has 30 missing values
  5. Missing values in text & numeric columns: "Region" is missing 128 values and "Credit Score" is missing 91 values
  6. Impossible outlier: "Employees" has an impossible max value of 9999
  7. Duplicate rows & category typos: Check exact duplicates and misspellings in "Industry"

Business Questions:
    1. Is there a seasonal pattern in loan applications? Which months have the highest loan volume, and how much above the monthly average?
    2. Which industries and regions have the highest loan paid-off rates, and which have the highest default rateS?
    3. How does the loan paid-off rate and default rate change across different interest rate tiers?

AI Disclosure: AI built into Visual Studio Code assisted with the code, but the author is responsible for edits and the final code. All findings and questions are my own work and represent my own analysis. 
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Load
DATA_FILE = "data/capstone_finance.csv"
df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())

# 2. Clean

# Standardize column names
# Reason: lowercase with underscores prevents KeyErrors from spaces and capitals
df.columns = df.columns.str.lower().str.replace(" ", "_")

# Parse application_date — format="mixed" rescues valid MM/DD/YYYY and month-name dates, while coercing junk ("00/00/0000", "TBD") to NaT
# Reason: dates must be datetime objects for time-based analysis without losing valid alternate formats
df["application_date"] = pd.to_datetime(df["application_date"], format="mixed", errors="coerce")

# Drop rows missing essential identifiers
# Reason: cannot track loan timelines without a valid application_date
df = df.dropna(subset=["application_date"])

# Fix loan_amount and profit: strip "$" and ",", convert to float
# Reason: currency strings cannot be summed or averaged until converted to floats
for col in ["loan_amount", "profit"]:
    df[col] = df[col].str.replace("$", "", regex=False)
    df[col] = df[col].str.replace(",", "", regex=False).astype(float)

# Keep negative profit values (521 defaulted loans)
# Reason: negative profit represents actual money lost on defaults; dropping them would mess up portfolio returns

# Fix category typos: case and spaces first, then the misspellings value_counts() shows
# Reason: merges misspelled industry labels into their actual categories
df["industry"] = df["industry"].str.strip().str.title()
df["industry"] = df["industry"].replace({
    "Resturants": "Restaurants",
    "Constrction": "Construction"
})

# Standardize remaining text columns and handle missing values
# Reason: fill missing region with "Unknown" to keep valid loans; fill missing credit_score with median to avoid offset
df["region"] = df["region"].str.strip().str.title().fillna("Unknown")
df["loan_status"] = df["loan_status"].str.strip().str.title()
df["credit_score"] = df["credit_score"].fillna(df["credit_score"].median())

# Remove impossible values that describe() reveals
# Reason: 9999 employees is an impossible placeholder value for a small business loan
df = df[df["employees"] != 9999]

# Remove duplicates
# Reason: duplicate records double count loans and cause higher portfolio totals
df = df.drop_duplicates()
print("Clean shape:", df.shape)

df.to_csv("data/clean_data.csv", index=False)

import os
os.makedirs("charts", exist_ok=True)

# 3. Derived columns

df["month"] = df["application_date"].dt.month
df["quarter"] = df["application_date"].dt.quarter
df["is_paid_off"] = df["loan_status"] == "Paid Off"
df["is_default"] = df["loan_status"] == "Default"
df["rate_tier"] = pd.cut(
    df["interest_rate"],
    bins=[0, 8.5, 11.5, 20],
    labels=["Low (<=8.5%)", "Medium (8.5–11.5%)", "High (>11.5%)"]
)

# 4. Descriptive Summary

print("\nDescriptive stats (clean):")
print(df.describe())
print("\nTotal profit by industry:")
print(df.groupby("industry")["profit"].sum().sort_values(ascending=False))

# 5. Business Question 1
# Is there a seasonal pattern in loan applications? Which months have the highest loan volume, and how much above the monthly average?
monthly_vol = df.groupby("month")["loan_amount"].sum() / 1e6  # in $ millions
avg_vol = monthly_vol.mean()
pct_above = ((monthly_vol - avg_vol) / avg_vol) * 100

print("\nQ1 — Monthly Loan Volume ($M) and % Above/Below Average:")
print(pd.DataFrame({"Volume ($M)": monthly_vol.round(2), "% vs Avg": pct_above.round(2)}))

plt.figure(figsize=(9, 5))
sns.barplot(x=monthly_vol.index, y=monthly_vol.values, color="steelblue")
plt.axhline(avg_vol, color="crimson", linestyle="--", label=f"Monthly Avg (${avg_vol:.2f}M)")
plt.title("Monthly Small-Business Loan Volume ($ Millions)")
plt.xlabel("Application Month")
plt.ylabel("Total Loan Volume ($ Millions)")
plt.legend()
plt.tight_layout()
plt.savefig("charts/q1_monthly_loan_volume.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding: Loan applications show that they are seasonal, peaking in March ($60.20M, or 44.93% above average) and September ($51.99M, or 25.15% above average), while dropping in midsummer and the end of the year.

# 6. Business Question 2
# Which industries and regions have the highest loan paid-off rates, and which have the highest default rateS?
ind_rates = (df.groupby("industry")[["is_paid_off", "is_default"]].mean() * 100).sort_values("is_paid_off", ascending=False)
reg_rates = (df[df["region"] != "Unknown"].groupby("region")[["is_paid_off", "is_default"]].mean() * 100).sort_values("is_paid_off", ascending=False)

print("\nQ2 - Paid-Off and Default Rates by Industry (%):")
print(ind_rates.round(2))
print("\nQ2 - Paid-Off and Default Rates by Region (%):")
print(reg_rates.round(2))

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
ind_rates.rename(columns={"is_paid_off": "Paid Off (%)", "is_default": "Default Rate (%)"}).plot(kind="bar", ax=axes[0], color=["seagreen", "indianred"])
axes[0].set_title("Loan Paid-Off vs. Default Rate by Industry")
axes[0].set_xlabel("Industry")
axes[0].set_ylabel("Percentage (%)")
axes[0].tick_params(axis="x", rotation=45)

reg_rates.rename(columns={"is_paid_off": "Paid Off (%)", "is_default": "Default Rate (%)"}).plot(kind="bar", ax=axes[1], color=["seagreen", "indianred"])
axes[1].set_title("Loan Paid-Off vs. Default Rate by Region")
axes[1].set_xlabel("Florida Region")
axes[1].set_ylabel("Percentage (%)")
axes[1].tick_params(axis="x", rotation=30)

plt.tight_layout()
plt.savefig("charts/q2_paid_off_default_rates.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding: Professional Services have the highest paid-off rate (16.38%) with low defaults (5.27%), and Restaurants have the highest default rate (19.88%) and lowest paid-off rate (11.49%), while regional repayment rates stay consistent across Tampa Bay, South Florida, and Central Florida.

# 7. Business Question 3
# How does the loan paid-off rate and default rate change across different interest rate tiers?
tier_rates = df.groupby("rate_tier", observed=False)[["is_paid_off", "is_default"]].mean() * 100

print("\nQ3 - Paid-Off and Default Rates by Interest Rate Tier (%):")
print(tier_rates.round(2))

ax = tier_rates.rename(columns={"is_paid_off": "Paid Off(%)", "is_default": "Default (%)"}).plot(kind="bar", figsize=(8, 5), color=["seagreen", "indianred"])
plt.title("Loan Paid-Off vs. Default Rate by Interest Rate Tier")
plt.xlabel("Interest Rate Tier")
plt.ylabel("Percentage (%)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("charts/q3_paid_off_default_rates_by_tier.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding: Default rates grow from 3.75% in low-rate loans to 19.47% in high-rate loans (>11.5%), showing that higher interest rates don't fully cover for the drastic increase in default risk.

# 8. Save Clean Data
df.to_csv("data/data_clean.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")