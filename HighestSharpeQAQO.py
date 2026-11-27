"""
Portfolio Optimization with QAOA - asset selection on PSX data.

Pipeline (after Min et al., "Portfolio Optimization with QAOA"):
  prices -> daily LOG returns -> mu, Sigma -> QUBO -> exact solver + QAOA (reps=3, COBYLA)
For each budget B = 1..n, QAOA proposes a portfolio; the candidates are then ranked by Sharpe ratio.

Usage:
  python HighestSharpeQAQO.py --csv data.csv --rf 0.07
  python HighestSharpeQAQO.py --demo                      # synthetic data, to test the setup

Accepted CSV layouts (auto-detected):
  1) Wide : Date, ABOT, MERIT, TREEET, THALL      (one price column per asset)
  2) Long : Date, Ticker, Close
"""
import argparse
import itertools

import numpy as np
import pandas as pd

from qiskit.primitives import StatevectorSampler
from qiskit_algorithms import NumPyMinimumEigensolver, QAOA
from qiskit_algorithms.optimizers import COBYLA
from qiskit_algorithms.utils import algorithm_globals
from qiskit_optimization import QuadraticProgram
from qiskit_optimization.algorithms import MinimumEigenOptimizer


# --------------------------------------------------------------------------
# 1. Data loading
# --------------------------------------------------------------------------
def load_prices(path, date_col="Date", ticker_col="Ticker", price_col="Close"):
    # sep=None sniffs the delimiter (comma or tab); dates like "Oct 9, 2020" are fine if quoted
    df = pd.read_csv(path, sep=None, engine="python", skipinitialspace=True)
    df.columns = [str(c).strip() for c in df.columns]
    if date_col not in df.columns:
        raise ValueError(f"CSV needs a '{date_col}' column. Found: {list(df.columns)}")
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col])

    if ticker_col in df.columns and price_col in df.columns:       # long format
        df[price_col] = _to_number(df[price_col])
        prices = df.pivot_table(index=date_col, columns=ticker_col, values=price_col)
    else:                                                           # wide format
        prices = df.set_index(date_col).apply(_to_number)

    n_before = len(prices)
    prices = prices.sort_index()                    # handles newest-first files
    prices = prices[~prices.index.duplicated(keep="first")]
    prices = prices.dropna(axis=1, how="all").dropna(axis=0, how="any")
    if n_before - len(prices) > 0:
        print(f"Note: dropped {n_before - len(prices)} of {n_before} rows (missing/duplicate).")
    if prices.shape[1] < 2:
        raise ValueError("Need at least 2 asset columns with valid prices.")
    return prices


def _to_number(s):
    """Convert '1,234.56' style strings (or plain numbers) to floats."""
    return pd.to_numeric(s.astype(str).str.replace(",", "", regex=False).str.strip(),
                         errors="coerce")


def make_demo_prices(n_assets=4, n_days=1500, seed=0):
    rng = np.random.default_rng(seed)
    names = [f"ASSET{i+1}" for i in range(n_assets)]
    cov = np.full((n_assets, n_assets), 0.00008) + np.eye(n_assets) * 0.0002
    rets = rng.multivariate_normal(rng.uniform(0.0002, 0.001, n_assets), cov, n_days)
    prices = 100 * np.cumprod(1 + rets, axis=0)
    idx = pd.bdate_range("2018-01-01", periods=n_days)
    return pd.DataFrame(prices, index=idx, columns=names)


# --------------------------------------------------------------------------
# 2. Returns, mu, Sigma
# --------------------------------------------------------------------------
def compute_stats(prices):
    returns = np.log(prices / prices.shift(1)).dropna()   # R_ij = ln(P_ij / P_i(j-1))
    mu = returns.mean().values                            # expected daily log return per asset
    sigma = returns.cov().values                          # covariance matrix
    return returns, mu, sigma


# --------------------------------------------------------------------------
# 3. QUBO:  min  -mu^T x + q x^T Sigma x + lambda (sum x - B)^2
# --------------------------------------------------------------------------
def build_qubo(mu, sigma, q, budget, penalty):
    n = len(mu)
    ones = np.ones((n, n))
    # (sum x)^2 = x^T 1 1^T x ;  expanding (sum x - B)^2 = (sum x)^2 - 2B sum x + B^2
    quad = q * sigma + penalty * ones
    lin = -mu - 2 * penalty * budget
    const = penalty * budget ** 2

    qp = QuadraticProgram("portfolio_qubo")
    for i in range(n):
        qp.binary_var(f"x{i}")
    qp.minimize(constant=const, linear=lin, quadratic=quad)
    return qp


# --------------------------------------------------------------------------
# 4. Solvers
# --------------------------------------------------------------------------
def solve_classical(qp):
    res = MinimumEigenOptimizer(NumPyMinimumEigensolver()).solve(qp)
    return [int(v) for v in res.x], res.fval


def solve_qaoa(qp, reps=3, shots=1000, seed=42, maxiter=200):
    algorithm_globals.random_seed = seed
    sampler = StatevectorSampler(default_shots=shots, seed=seed)
    qaoa = QAOA(sampler=sampler, optimizer=COBYLA(maxiter=maxiter), reps=reps)
    res = MinimumEigenOptimizer(qaoa).solve(qp)
    return [int(v) for v in res.x], res.fval


# --------------------------------------------------------------------------
# 5. Sharpe ratio (equal weights across selected assets, annualised)
# --------------------------------------------------------------------------
def sharpe_stats(x, mu, sigma, rf_annual=0.07, periods=252):
    x = np.asarray(x, dtype=float)
    if x.sum() == 0:
        return -np.inf, 0.0, 0.0
    w = x / x.sum()
    ret = float(mu @ w) * periods
    vol = float(np.sqrt(w @ sigma @ w)) * np.sqrt(periods)
    return (ret - rf_annual) / vol, ret, vol


# --------------------------------------------------------------------------
# 6. Main
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", help="path to your price CSV")
    ap.add_argument("--demo", action="store_true", help="use synthetic data")
    ap.add_argument("--date-col", default="Date")
    ap.add_argument("--ticker-col", default="Ticker")
    ap.add_argument("--price-col", default="Close")
    ap.add_argument("--budget", type=int, default=2, help="B, used when --no-sweep is set")
    ap.add_argument("--no-sweep", action="store_true",
                    help="only run QAOA for --budget instead of every size 1..n")
    ap.add_argument("--rf", type=float, default=0.07,
                    help="annual risk-free rate for Sharpe, e.g. 0.07 for 7%%")
    ap.add_argument("--q", type=float, default=0.5, help="risk aversion")
    ap.add_argument("--penalty", type=float, default=None, help="lambda (default auto)")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--shots", type=int, default=1000)
    ap.add_argument("--runs", type=int, default=10, help="QAOA runs (seeds) per budget")
    args = ap.parse_args()

    if args.demo:
        prices = make_demo_prices()
    elif args.csv:
        prices = load_prices(args.csv, args.date_col, args.ticker_col, args.price_col)
    else:
        ap.error("provide --csv FILE or --demo")

    tickers = list(prices.columns)
    n = len(tickers)
    if n > 20:
        print("Warning: >20 assets means a >20-qubit simulation; this will be slow.")
    _, mu, sigma = compute_stats(prices)

    penalty = args.penalty
    if penalty is None:
        penalty = 2 * (np.abs(mu).max() + args.q * np.abs(sigma).max())
    budgets = [args.budget] if args.no_sweep else list(range(1, n + 1))

    print(f"Assets ({n}): {tickers}")
    print(f"Days of returns: {len(prices) - 1} | q={args.q} lambda={penalty:.6g} "
          f"rf={args.rf:.2%} | budgets: {budgets}\n")

    names = lambda x: [t for t, s in zip(tickers, x) if s]

    # --- QAOA for each budget, collect every distinct portfolio it returns ---
    candidates = {}   # portfolio tuple -> (sharpe, ret, vol)
    for B in budgets:
        qp = build_qubo(mu, sigma, args.q, B, penalty)
        exact_x, _ = solve_classical(qp)
        found = []
        for r in range(args.runs):
            x, _ = solve_qaoa(qp, reps=args.reps, shots=args.shots, seed=r)
            found.append(tuple(x))
        for s in set(found):
            candidates[s] = sharpe_stats(s, mu, sigma, args.rf)
        best_here = max(set(found), key=lambda s: candidates[s][0])
        hit = np.mean([list(s) == exact_x for s in found])
        print(f"  B={B}: QAOA best {list(best_here)} {names(best_here)} "
              f"| matches exact MV solver in {hit:.0%} of {args.runs} runs")

    # --- Highest Sharpe among everything QAOA returned ---
    best = max(candidates, key=lambda s: candidates[s][0])
    sh, ret, vol = candidates[best]

    # --- Benchmark: exhaustive search over every non-empty portfolio ---
    all_sets = [b for b in itertools.product([0, 1], repeat=n) if sum(b) > 0]
    ranked = sorted(all_sets, key=lambda s: -sharpe_stats(s, mu, sigma, args.rf)[0])
    gbest = ranked[0]
    gsh = sharpe_stats(gbest, mu, sigma, args.rf)

    print("\n" + "=" * 66)
    print("BEST RISK-ADJUSTED PORTFOLIO FOUND BY QAOA (highest Sharpe)")
    print("=" * 66)
    print(f"Assets      : {names(best)}   bitstring {list(best)}")
    print(f"Sharpe ratio: {sh:.3f}")
    print(f"Annual return: {ret:.2%} | Annual volatility: {vol:.2%} | rf: {args.rf:.2%}")
    print("(equal weights across the selected assets)")

    print("\nExhaustive check (all portfolios ranked by Sharpe):")
    print(f"{'Rank':<6}{'Assets':<34}{'Sharpe':>8}{'Return':>10}{'Vol':>9}")
    for i, s in enumerate(ranked[:8], 1):
        a, b, c = sharpe_stats(s, mu, sigma, args.rf)
        mark = "  <- QAOA pick" if s == best else ""
        print(f"{i:<6}{str(names(s)):<34}{a:>8.3f}{b:>10.2%}{c:>9.2%}{mark}")
    if best == gbest:
        print("\nQAOA's pick equals the true highest-Sharpe portfolio.")
    else:
        print(f"\nNote: true highest-Sharpe portfolio is {names(gbest)} "
              f"(Sharpe {gsh[0]:.3f}); QAOA's mean-variance search did not return it.")


if __name__ == "__main__":
    main()