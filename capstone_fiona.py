"""
ISM2411 Capstone — Small-Business Loan Portfolio Analysis
Author: Fiona Harlan
Milestone 13

Observed Data Issues:
  1. Messy column names: All 11 columns contain spaces and capital letters
  2. Money stored as text: "Loan Amount" and "Profit" are stored as strings with "$" and "," symbols
  3. Negative profit values: "Profit" contains negative amounts representing real money lost on defaults
  4. Unparsed dates & blanks: "Application Date" is stored as text and has 30 missing values
  5. Missing values in text & numeric columns: "Region" is missing 128 values and "Credit Score" is missing 91 values
  6. Impossible outlier: "Employees" has an impossible max value of 9999
  7. Duplicate rows & category typos: Check exact duplicates and misspellings in "Industry"

Business Questions:
    1.
    2.
    3.

AI Disclosure: 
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

