"""Generate a SYNTHETIC stand-in with the same schema as Kaggle's creditcard.csv.

For development / CI only. Metrics on this data mean nothing; download the real dataset for results:
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def make(n=30000, fraud_rate=0.005, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < fraud_rate).astype(int)
    X = rng.normal(size=(n, 28))
    shift = np.zeros(28)
    shift[[3, 10, 11, 13, 16]] = [1.8, -2.2, -2.5, -2.8, -2.0]   # a few discriminative components
    X[y == 1] += shift + rng.normal(scale=0.7, size=(y.sum(), 28))
    amount = np.where(y == 1, rng.lognormal(3.5, 1.6, n), rng.lognormal(3.3, 1.4, n)).round(2)
    df = pd.DataFrame(X, columns=[f"V{i}" for i in range(1, 29)])
    df.insert(0, "Time", np.sort(rng.uniform(0, 172792, n)).round(0))
    df["Amount"] = amount
    df["Class"] = y
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30000)
    ap.add_argument("--out", default="data/raw/creditcard.csv")
    a = ap.parse_args()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    make(a.n).to_csv(a.out, index=False)
    print("wrote", a.out)
