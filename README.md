# QAOA Portfolio Optimization on PSX Historical Data

Code for the paper *Implementing QAOA Portfolio Optimization on Pakistan Stock Exchange Historical Data* by Muhammad Ali (FAST School of Management, FAST-NU Lahore).

The project applies the QUBO/QAOA pipeline of Min et al. (*Portfolio Optimization with QAOA*, KICS Conf., 2025) to four PSX stocks (ABOT, MERIT, TREET, THALL), using daily log returns from 2014-01-01 to 2020-10-09 (1,627 returns) and a 7% annual risk-free rate (SBP policy rate, Oct 2020). Everything runs on a simulator; this is a proof of concept, not a claim of quantum advantage.

## Files

| File | Purpose |
|---|---|
| `HighestSharpeQAQO.py` | Asset selection: QAOA solves a QUBO for each budget B = 1..4, then candidates are ranked by Sharpe ratio. |
| `weights_qaoa.py` | Weight-encoded QAOA: 12 qubits, weights in 25% steps, swept over risk aversion q. |
| `paper_numbers.py` | Prints all paper tables: mean returns, covariance, Sharpe ranking, tangency portfolio, grid optimum, 500-sample random search. |
| `qaoa_psx_portfolio.tex` | The paper (IEEE conference format). |

## Data

`data.csv` is not included. Download the *Pakistan Stock Exchange (PSX) Complete Dataset* from Kaggle (https://www.kaggle.com/datasets/soachishti/pakistan-stock-exchange-psx-complete-dataset) and build a CSV with a `Date` column and one closing-price column each for `ABOT`, `MERIT`, `TREEET` and `THALL`, from 2014-01-01 to 2020-10-09. Prices are unadjusted for dividends.

## Setup

Qiskit 1.4.6 was used, with `qiskit-algorithms` and `qiskit-optimization`, plus `numpy`, `pandas` and `scipy`.

```
pip install qiskit==1.4.6 qiskit-algorithms qiskit-optimization numpy pandas scipy
```

## Run

```
# 1. Asset selection (Tables III and IV)
python HighestSharpeQAQO.py --csv data.csv --rf 0.07

# 2. Weight-encoded QAOA (Table VI)
python weights_qaoa.py --csv data.csv --rf 0.07 --runs 3

# 3. Statistics and benchmarks (Tables I, II, IV, V)
python paper_numbers.py --csv data.csv --rf 0.07
```

Run all three from the same folder. QAOA settings: 3 layers, COBYLA (max 200 iterations), `StatevectorSampler` with 1,000 shots.

## Main results (annualised Sharpe ratio, rf = 7%)

| Portfolio | Sharpe |
|---|---|
| Long-only tangency (22.1% ABOT / 77.9% THALL) | 0.323 |
| QAOA weight-encoded (25% ABOT / 75% THALL) | 0.323 |
| QAOA equal-weight pick (THALL alone) | 0.312 |
| ABOT + THALL, 50/50 | 0.286 |
| Best of 500 random weight vectors | 0.232 |

QAOA matched the exact classical solution in every asset-selection run, and in 11 of 15 weight-encoded runs (it was less reliable at high risk aversion).

## Limitations

Four assets chosen without a formal criterion, price returns only (no dividends), a noiseless simulator, a coarse 25% weight grid, a few runs per setting, and an in-sample period with no train/test split. With so few assets, brute force is instant, so no speed advantage is claimed.

## Contact

Muhammad Ali, l235565@lhr.nu.edu.pk# Qaqo-Portfolio-Optimisation
