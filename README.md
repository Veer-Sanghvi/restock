<p align="center">
  <img src="assets/readme/banner.png" alt="Pallet racking for SKU 22197, one bay per backtest week, with the actual demand, the 4-week moving average forecast, the measured safety stock and the resulting hold level called out in the week of 2011-11-07" width="100%">
</p>

<h1 align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/wordmark-dark.png"><img src="assets/readme/wordmark-light.png" alt="restock" height="56"></picture></h1>

Forecast next week's demand, then answer the question a stockroom actually asks: how many units do I hold? Built on a year of real retail transactions, backtested honestly, and scored in units of stock, not just error metrics. The finding: the boring model won, and this README says so instead of hiding it.

<p>
  <a href="https://www.python.org/downloads/release/python-3120/"><img alt="Python 3.12" src="https://img.shields.io/badge/python-3.12-C6F432?style=flat-square&labelColor=141415"></a>
  <a href="https://github.com/Veer-Sanghvi/restock/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/Veer-Sanghvi/restock/actions/workflows/ci.yml/badge.svg"></a>
  <a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/license-MIT-C6F432?style=flat-square&labelColor=141415"></a>
  <a href="CITATION.cff"><img alt="Cite" src="https://img.shields.io/badge/cite-CITATION.cff-A3A3A6?style=flat-square&labelColor=141415"></a>
</p>

## The operations problem

A stockroom runs on three numbers per SKU: the demand it expects next week, the safety stock it holds against being wrong, and the service level that safety stock is meant to deliver. The forecast model only matters through the first two. Forecast error sets the safety stock, safety stock sets the shelf space and the cash tied up in it, and the service level is the promise being paid for. This repo treats forecasting as that industrial engineering problem: pick the model that leaves the right amount of stock on the shelf at 95 percent service, and say plainly which one that is.

**Provenance, stated plainly.** This is a public rebuild of the supply chain half of my 2022 machine learning internship at Corizo. The original code and data are not mine to publish, so this repo reimplements the approach on the public UCI Online Retail dataset: 540,000 transactions from a UK retailer, December 2010 to December 2011, aggregated here into weekly demand for the 24 best-selling SKUs.

## The contest

One-week-ahead demand forecasts, rolled forward over the last 12 weeks. Each week, every model sees only the past, predicts the next week, and gets scored against what customers actually ordered. The challengers are the two baselines every operations team already uses without calling them models.

| Model | RMSE [units/wk] | MAE [units/wk] |
|---|---|---|
| Naive (last week's number) | 785 | 437 |
| **4-week moving average** | **641** | **362** |
| LightGBM (lags, moving average, week-of-year, SKU) | 683 | 406 |

Numbers are from the committed [`metrics.json`](metrics.json), rounded to whole units.

The moving average wins. LightGBM got a fair fight, not a token one: a Tweedie objective for skewed counts (762), a log-transformed target (748), smaller trees (752), and an L1 objective (762) were all tried, and every variant still lost to the 4-week average. An adversarial review pass also caught week-of-year being fed in as a categorical the model could never match on one year of data; fixing it to numeric improved LightGBM from 748 to 683 RMSE, and the baseline still won.

![Backtest on the best-selling SKU](figures/backtest-top-sku.png)

The chart shows why. With one year of history, the model has never seen a holiday season, so it cannot know that November means a ramp; it under-forecasts the surge while the dumb baselines at least chase it. Gradient boosting earns its keep on years of history and hundreds of series. On 24 SKUs and 40 training weeks, it has nothing to learn that the average does not already know. Knowing which regime you are in is the actual skill.

## Forecasts are inventory decisions

Forecast error is not an abstract number; it sets the safety stock you must hold to hit a service level. The textbook shortcut multiplies each SKU's error sigma by 1.645, which assumes the errors are normal. Instead of assuming that, this repo measures it: standardize every backtest residual by its SKU's sigma, pool them, and take the empirical 95th percentile. The measured factors come out between 1.92 and 2.19, so the Gaussian shortcut under-covers the shelf by 20 to 33 percent here.

| Model | Factor, assumed (Gaussian) | Factor, measured (95th pct) | Safety stock, assumed [units] | Safety stock, measured [units] | Saved vs naive [units] |
|---|---|---|---|---|---|
| Naive (last week's number) | 1.645 | 2.02 | 24,226 | 29,739 | |
| 4-week moving average | 1.645 | 2.19 | 19,765 | 26,337 | 3,402 |
| LightGBM | 1.645 | 1.92 | 21,602 | 25,253 | 4,487 |

Totals are summed over the 24 SKUs at a 95 percent service level, from [`metrics.json`](metrics.json).

![Safety stock by method](figures/safety-stock.png)

Measured honestly, the ranking twists. The moving average wins the accuracy contest, but LightGBM needs the least stock on the shelf (25,253 units against the moving average's 26,337), because its misses have the best-behaved upper tail (factor 1.92 against 2.19) and the tail is what prices the shelf. The gap is about 4 percent, inside the noise of a 288-residual quantile, so the durable lesson is not "LightGBM secretly won." It is that average error and tail behavior are different questions, a stockroom pays for the second one, and either model choice frees 3,400 to 4,500 units against naive forecasting at the same service level.

## How the decision is made

1. **Backtest with a rolling origin.** For each of the last 12 weeks, fit on everything before that week, forecast it, record the residual. Every prediction used only information available at the time.
2. **Error sigma per SKU.** The RMSE of a SKU's 12 residuals is its forecast error sigma for that model.
3. **Service factor, measured.** Standardize every residual by its SKU's sigma, pool the 288 across the catalog, and take the one-sided 95th percentile. Normal errors would land near 1.645; these land at 1.92 to 2.19.
4. **Safety stock.** Factor times sigma, per SKU, summed over the catalog. That sum is the stock held purely against forecast error, and it is the number the comparison is scored in.
5. **The hold level.** For a weekly review with a one-week horizon, the textbook order-up-to level is next week's forecast plus the safety stock. The banner above applies that to one bay: SKU 22197 in the week of 2011-11-07, where the 4-week average forecast 1,495 units, its measured safety stock was 2,062 units (2.19 times a sigma of 942), the hold level came to 3,557 units, and actual demand was 3,900. That is the holiday ramp a one-year model cannot see, drawn at carton scale. The values come from [`assets/readme/scene/backtest.json`](assets/readme/scene/backtest.json), which the export script checks against `metrics.json` before writing.

## Decisions, and why

- **Baselines first, and treated as opponents.** Naive and moving-average forecasting is what a stockroom does by default. A model that cannot beat them should not be deployed, and here one of them won.
- **Rolling-origin backtest, not one split.** Time series punish careless validation; every prediction here used only information available at the time.
- **Demand means orders.** Cancellations, returns, and non-product codes (postage, bank charges) are removed, and each SKU's series starts at its first sale so pre-launch zeros do not read as demand.
- **Scored in units of stock.** RMSE decides the ranking; safety stock states the consequence.
- **The losing model stays in the repo.** Deleting LightGBM after it lost would make this a story instead of an experiment.

## Stated limits

- The Gaussian 1.645 factor is shown only as the textbook reference; the decision numbers use the measured 95th percentile of pooled standardized residuals (288 of them), which is honest but still a quantile from finite data.
- Each per-SKU error sigma comes from 12 backtest residuals, so the stock totals are point estimates, not tight ones.
- The backtest window covers the autumn ramp into the holidays, the hardest regime for a model that has never seen a December. In a stable season the ranking could narrow; with several years of history it could flip. That is the regime argument, and this dataset cannot settle it.
- The dataset records orders, not stock on hand, so the hold level above is the order-up-to target implied by the forecast and safety stock, not an observed inventory position.
- The pinned versions in requirements.txt are mandatory, not a suggestion; the code uses pandas 3.0 APIs.

## Quick start

```
python3 -m venv .venv
./.venv/bin/pip install -r requirements.txt
./.venv/bin/python restock.py
```

`data/weekly_demand.csv` is committed, so the model step runs without the 23 MB raw download. To rebuild it from source, fetch the [UCI Online Retail dataset](https://archive.ics.uci.edu/dataset/352/online+retail) (Chen, 2015) and run `python prepare_data.py "Online Retail.xlsx"`. Exact numbers shift slightly with platform and library versions; the tables above come from the committed `metrics.json`.

To regenerate the banner, `./.venv/bin/python assets/readme/scene/export_backtest.py` re-runs the backtest and writes `backtest.json`, then `node assets/readme/scene/render.mjs` renders `scene.html` (three.js 0.160.0, pinned from jsDelivr) with headless Chromium via Playwright.

## Related research

Each line says what the paper covers and where it touches restock. None of them claims restock extends it.

1. [Hyndman and Koehler (2006). Another look at measures of forecast accuracy. International Journal of Forecasting.](https://doi.org/10.1016/j.ijforecast.2006.03.001) The standard reference on forecast error metrics, relevant to the RMSE and MAE backtest.
2. [Makridakis et al. (2022). M5 accuracy competition: Results, findings, and conclusions. International Journal of Forecasting.](https://doi.org/10.1016/j.ijforecast.2021.11.013) M5 found LightGBM strong on large retail datasets, context for the finding here that it lost to a moving average on 24 SKUs and one year of data.
3. [Trapero et al. (2019). Empirical safety stock estimation based on kernel and GARCH models. Omega.](https://doi.org/10.1016/j.omega.2018.05.004) Sets safety stock from the measured error distribution instead of assuming normal errors, the same move restock makes with its empirical 95th-percentile factors.
4. [Syntetos and Boylan (2005). The accuracy of intermittent demand estimates. International Journal of Forecasting.](https://doi.org/10.1016/j.ijforecast.2004.10.001) Shows how moving-average and smoothing methods hold up on lumpy retail demand, the regime where the baseline won.
5. [Chen et al. (2012). Data mining for the online retail industry: A case study of RFM model-based customer segmentation using data mining. Journal of Database Marketing & Customer Strategy Management.](https://doi.org/10.1057/dbm.2012.17) The paper that introduced the UCI Online Retail dataset this repo is built on; cite it for the data.

## Cite

To cite this repository, GitHub reads [`CITATION.cff`](CITATION.cff); the "Cite this repository" button on the repo page gives APA and BibTeX.

---

Veer Sanghvi · Mechanical Engineering, Wentworth Institute of Technology · [portfolio](https://veer-sanghvi.github.io/) · companion repo: [guzzler](https://github.com/Veer-Sanghvi/guzzler)
