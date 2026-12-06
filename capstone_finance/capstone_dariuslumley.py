"""
ISM2411 Capstone — Finance Analysis
Author: Darius Lumley
Date:   12/6/2026
Business Questions:
  1. How does the default rate change as credit scores fall?
  2. Which industries make the bank money, and which lose it?
  3. Do riskier borrowers pay enough extra interests to cover the losses.

AI Disclosure: Used ai mainly for syntax, helping me debug when I didnt understand why the code wasnt running. Also for saving the clean data, and Data file,(line 18)
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
# ── 1. LOAD ───────────────────────────────────────────────────
DATA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "capstone_finance.csv")
df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())

# ── 2. CLEAN ──────────────────────────────────────────────────

# Standardize column names
df.columns = df.columns.str.lower().str.replace(" ", "_")

# Remove exact duplicate rows
# Reason: a loan listed twice double-counts exposure, defaults and profit
df = df.drop_duplicates()

# Parse application_date - coerce bad dates ("TBD", "00/00/0000", "2025-13-01") to NaT
# Reason: mixed text formats cannot be sorted or grouped by month/quarter
df["application_date"] = pd.to_datetime(
    df["application_date"], format="mixed", errors="coerce"
)

# Recover dates from neighboring loans when both neighbors share the same date
# Reason: loan_id is issued in date order, so if the loans before and after
# have the same date, the missing one must too - no guessing involved
before = df["application_date"].ffill()
after = df["application_date"].bfill()
df["application_date"] = df["application_date"].fillna(before.where(before == after))

# Drop rows still missing a usable date
# Reason: cannot place a loan in a month/quarter without an application date
df = df.dropna(subset=["application_date"])

# Fix loan_amount and profit: strip "$" and ",", convert to float
# Reason: currency text cannot be summed or averaged
for col in ["loan_amount", "profit"]:
    df[col] = df[col].str.replace("$", "", regex=False)
    df[col] = df[col].str.replace(",", "", regex=False).astype(float)

# Reason: negative profit = defaulted loans, i.e. real losses. Dropping them
# would hide the portfolio's main risk and overstate profitability

# Remove impossible values that describe() reveals
# Reason: employees of 9999 is a placeholder someone typed (next largest is 415)
df = df[df["employees"] != 9999]

# Fill missing credit_score with median (low %, aggregate impact minimal)
df["credit_score"] = df["credit_score"].fillna(df["credit_score"].median())

# Fill missing region with "Unknown"
# Reason: keeps the loan in portfolio totals and makes the data gap visible
df["region"] = df["region"].fillna("Unknown")

# Fix category typos: case and spaces first, then the misspellings
# that value_counts() shows
df["industry"] = df["industry"].str.strip().str.title()
df["industry"] = df["industry"].replace(
    {"Resturants": "Restaurants", "Constrction": "Construction"}
)

# ── 3. DERIVED COLUMNS ────────────────────────────────────────
df["month"] = df["application_date"].dt.month
df["quarter"] = df["application_date"].dt.quarter
df["is_default"] = (df["loan_status"] == "Default").astype(int)
df["profit_margin"] = df["profit"] / df["loan_amount"]

# ── 4. DESCRIPTIVE SUMMARY ───────────────────────────────────
print("\nClean shape:", df.shape)
print("\nDescriptive stats (clean):")
print(df.describe())
print("\nProfit by region:")
print(df.groupby("region")["profit"].sum().sort_values(ascending=False))
print("\nProfit by industry:")
print(df.groupby("industry")["profit"].sum().sort_values(ascending=False))
print("\nDefault rate by industry:")
default_rate = df.groupby("industry")["is_default"].mean().sort_values(ascending=False)
print(default_rate)

sns.barplot(x=default_rate.values, y=default_rate.index)
plt.title("Default rate by industry")
plt.xlabel("Default rate")
plt.tight_layout()
plt.savefig("default_rate_by_industry.png")

# ── 5. BUSINESS QUESTION 1 ────────────────────────────────────
# Q1: How does the default rate change as credit scores fall?
bins = [0, 600, 650, 700, 750, 900]
labels = ["<600", "600-649", "650-699", "700-749", "750+"]
df["credit_band"] = pd.cut(df["credit_score"], bins=bins, labels=labels, right=False)

by_band = df.groupby("credit_band", observed=True).agg(
    loans=("loan_id", "count"),
    default_rate=("is_default", "mean"),
    avg_interest=("interest_rate", "mean"),
    avg_profit=("profit", "mean"),
    total_profit=("profit", "sum"),
)
print("\nCredit band summary:")
print(by_band)

plt.figure(figsize=(8, 5))
sns.barplot(x=by_band.index, y=by_band["default_rate"] * 100, color="steelblue")
plt.title("Default rate by credit score band")
plt.xlabel("Credit score band")
plt.ylabel("Default rate (%)")
plt.tight_layout()
plt.savefig("q1_default_rate_by_credit.png")
plt.show()
# Finding: Default rate climbs steadily as scores fall, from about 3% for 750+ borrowers to about 27% for those under 600 (roughly 8x higher).

# ── 6. BUSINESS QUESTION 2 ────────────────────────────────────
# Q2: Which industries make the bank money, and which lose it?
ind = df.groupby("industry").agg(
    loans=("loan_id", "count"),
    total_profit=("profit", "sum"),
    avg_profit=("profit", "mean"),
    default_rate=("is_default", "mean"),
).sort_values("total_profit", ascending=False)
print("\nIndustry profitability:")
print(ind)

plt.figure(figsize=(9, 5))
colors = ["seagreen" if v >= 0 else "firebrick" for v in ind["total_profit"]]
plt.barh(ind.index, ind["total_profit"] / 1e6, color=colors)
plt.axvline(0, color="black", linewidth=0.8)
plt.gca().invert_yaxis()
plt.title("Total profit by industry")
plt.xlabel("Total profit ($ millions)")
plt.ylabel("Industry")
plt.tight_layout()
plt.savefig("q2_profit_by_industry.png")
plt.show()
# Finding: Technology, Professional Services and Healthcare earn about $5.0M combined, while Restaurants alone lose about $4.5M and Construction, Retail and Agriculture also lose money.

# ── 7. BUSINESS QUESTION 3 ────────────────────────────────────
# Q3: Do riskier borrowers pay enough extra interest to cover the losses?
fig, ax1 = plt.subplots(figsize=(9, 5))
ax1.bar(by_band.index.astype(str), by_band["avg_profit"],
        color=["firebrick" if v < 0 else "seagreen" for v in by_band["avg_profit"]])
ax1.axhline(0, color="black", linewidth=0.8)
ax1.set_xlabel("Credit score band")
ax1.set_ylabel("Average profit per loan ($)")
ax2 = ax1.twinx()
ax2.plot(by_band.index.astype(str), by_band["avg_interest"], color="navy", marker="o")
ax2.set_ylabel("Average interest rate (%)")
plt.title("Interest charged vs. profit kept, by credit band")
fig.tight_layout()
plt.savefig("q3_interest_vs_profit.png")
plt.show()
# Finding: No - borrowers below 650 pay 12-14% interest versus 7-9% for prime borrowers, but still lose $2,700-$5,500 per loan on average, and the 650-699 band is also negative; only 700+ borrowers are profitable.

# ── 8. SAVE CLEAN DATA ────────────────────────────────────────
os.makedirs("data", exist_ok=True)
df.to_csv("data/clean_data.csv", index=False)