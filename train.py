"""Train and save models predicting coffee rating."""

import pickle

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor

URL = (
    "https://raw.githubusercontent.com/leontoddjohnson/datasets/"
    "refs/heads/main/data/coffee_analysis.csv"
)

ROAST_MAP = {
    "Light": 0,
    "Medium-Light": 1,
    "Medium": 2,
    "Medium-Dark": 3,
    "Dark": 4,
}


def roast_category(value):
    """Map a roast label to a numerical category (NaN if unknown)."""
    return ROAST_MAP.get(value, np.nan)


df = pd.read_csv(URL)

# Exercise 1: linear regression on 100g_USD
lr = LinearRegression()
lr.fit(df[["100g_USD"]].values, df["rating"].values)

with open("model_1.pickle", "wb") as f:
    pickle.dump(lr, f)

# Exercise 2: decision tree on 100g_USD and roast_cat
df["roast_cat"] = df["roast"].map(roast_category)

dtr = DecisionTreeRegressor()
dtr.fit(df[["100g_USD", "roast_cat"]].values, df["rating"].values)

with open("model_2.pickle", "wb") as f:
    pickle.dump(dtr, f)
