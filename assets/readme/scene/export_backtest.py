"""Export the best-selling SKU's rolling backtest for the README banner.

Same data prep, features and rolling-origin loop as restock.py, run on the
committed data/weekly_demand.csv. Writes backtest.json next to this file and
asserts the pooled RMSE matches metrics.json, so the banner's numbers are the
repo's numbers.

Run from the repo root:  ./.venv/bin/python assets/readme/scene/export_backtest.py
(On macOS without a system libomp, prefix with
 DYLD_LIBRARY_PATH=.venv/lib/python3.12/site-packages/sklearn/.dylibs)
"""
import json
import pathlib

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[3]
OUT = pathlib.Path(__file__).with_name("backtest.json")
RNG = 42
BACKTEST_WEEKS = 12

df = pd.read_csv(ROOT / "data/weekly_demand.csv", parse_dates=["week"])
df = df.sort_values(["sku", "week"]).reset_index(drop=True)
df = df[df["week"] < df["week"].max()]
df = df[df.groupby("sku")["units"].cumsum() > 0].reset_index(drop=True)
for k in (1, 2, 3, 4):
    df[f"lag{k}"] = df.groupby("sku")["units"].shift(k)
df["ma4"] = df.groupby("sku")["units"].shift(1).rolling(4).mean().values
df["woy"] = df["week"].dt.isocalendar().week.astype(int)
df["sku_id"] = df["sku"].astype("category").cat.codes
df = df.dropna().reset_index(drop=True)
FEATURES = ["lag1", "lag2", "lag3", "lag4", "ma4", "woy", "sku_id"]

weeks = sorted(df["week"].unique())
rows = []
for wk in weeks[-BACKTEST_WEEKS:]:
    train, test = df[df["week"] < wk], df[df["week"] == wk].copy()
    model = lgb.LGBMRegressor(num_leaves=15, learning_rate=0.06, n_estimators=300,
                              min_child_samples=20, subsample=0.8, colsample_bytree=0.8,
                              random_state=RNG, verbose=-1)
    model.fit(train[FEATURES], train["units"], categorical_feature=["sku_id"])
    test["pred_lgbm"] = np.clip(model.predict(test[FEATURES]), 0, None)
    test["pred_naive"] = test["lag1"]
    test["pred_ma4"] = test["ma4"]
    rows.append(test)
bt = pd.concat(rows, ignore_index=True)

rmse = lambda a, p: float(np.sqrt(np.mean((a - p) ** 2)))
metrics = json.loads((ROOT / "metrics.json").read_text())
for name, col in {"naive_last_week": "pred_naive", "moving_average_4wk": "pred_ma4",
                  "lightgbm": "pred_lgbm"}.items():
    got, want = rmse(bt["units"], bt[col]), metrics["overall"][name]["rmse"]
    assert abs(got - want) < 1.0, f"{name}: backtest RMSE {got:.2f} != metrics.json {want:.2f}"

top = df.groupby("sku")["units"].sum().idxmax()
s = bt[bt["sku"] == top]
sigma_ma4 = rmse(s["units"], s["pred_ma4"])
z = metrics["empirical_z95"]["moving_average_4wk"]
OUT.write_text(json.dumps({
    "sku": str(top),
    "model": "moving_average_4wk",
    "empirical_z95": z,
    "sigma_units": round(sigma_ma4, 1),
    "safety_stock_units": round(z * sigma_ma4),
    "weeks": [{"week": w.strftime("%Y-%m-%d"), "actual": int(a), "naive": int(n),
               "ma4": round(float(m), 1), "lightgbm": round(float(l), 1)}
              for w, a, n, m, l in zip(s["week"], s["units"], s["pred_naive"],
                                       s["pred_ma4"], s["pred_lgbm"])],
}, indent=1))
print(f"wrote {OUT.relative_to(ROOT)}: SKU {top}, sigma {sigma_ma4:.1f}, "
      f"safety stock {z} x sigma = {z * sigma_ma4:.0f} units")
