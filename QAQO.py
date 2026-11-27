
import argparse
import itertools

import numpy as np
import pandas as pd

# from qiskit.primitives import Sampler
from qiskit_algorithms import NumPyMinimumEigensolver, QAOA
from qiskit_algorithms.optimizers import COBYLA
from qiskit_algorithms.utils import algorithm_globals
from qiskit_optimization import QuadraticProgram
from qiskit_optimization.algorithms import MinimumEigenOptimizer
from qiskit.primitives import StatevectorSampler


# --------------------------------------------------------------------------
# 1. Data loading (replaces yfinance)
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
# 2. Returns, mu, Sigma  (Eq. 1 and 2)
# --------------------------------------------------------------------------
def compute_stats(prices):
    returns = prices.pct_change().dropna()          # R_ij = (P_ij - P_i(j-1)) / P_i(j-1)
    mu = returns.mean().values                      # expected daily return per asset
    sigma = returns.cov().values                    # covariance matrix
    return returns, mu, sigma


# --------------------------------------------------------------------------
# 3. QUBO (Eq. 3):  min  -mu^T x + q x^T Sigma x + lambda (sum x - B)^2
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


def objective(x, mu, sigma, q, budget, penalty):
    x = np.asarray(x, dtype=float)
    return float(-mu @ x + q * x @ sigma @ x + penalty * (x.sum() - budget) ** 2)


# --------------------------------------------------------------------------
# 4. Solvers
# --------------------------------------------------------------------------
def brute_force(mu, sigma, q, budget, penalty):
    best_x, best_val = None, np.inf
    for bits in itertools.product([0, 1], repeat=len(mu)):
        val = objective(bits, mu, sigma, q, budget, penalty)
        if val < best_val:
            best_x, best_val = bits, val
    return list(best_x), best_val


def solve_classical(qp):
    res = MinimumEigenOptimizer(NumPyMinimumEigensolver()).solve(qp)
    return [int(v) for v in res.x], res.fval


def solve_qaoa(qp, reps=3, shots=1000, seed=42, maxiter=200):
    algorithm_globals.random_seed = seed
    # sampler = Sampler(options={"shots": shots, "seed": seed})
    sampler = StatevectorSampler(default_shots=shots, seed=seed)
    qaoa = QAOA(sampler=sampler, optimizer=COBYLA(maxiter=maxiter), reps=reps)
    res = MinimumEigenOptimizer(qaoa).solve(qp)
    return [int(v) for v in res.x], res.fval


# --------------------------------------------------------------------------
# 5. Main
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", help="path to your price CSV")
    ap.add_argument("--demo", action="store_true", help="use synthetic data")
    ap.add_argument("--date-col", default="Date")
    ap.add_argument("--ticker-col", default="Ticker")
    ap.add_argument("--price-col", default="Close")
    ap.add_argument("--budget", type=int, default=2, help="B: number of assets to pick")
    ap.add_argument("--q", type=float, default=0.5, help="risk aversion")
    ap.add_argument("--penalty", type=float, default=None,
                    help="lambda; default = auto (scaled to the data)")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--shots", type=int, default=1000)
    ap.add_argument("--runs", type=int, default=20,
                    help="independent QAOA runs with different seeds (paper: 1000)")
    args = ap.parse_args()

    if args.demo:
        prices = make_demo_prices()
    elif args.csv:
        prices = load_prices(args.csv, args.date_col, args.ticker_col, args.price_col)
    else:
        ap.error("provide --csv FILE or --demo")

    tickers = list(prices.columns)
    n = len(tickers)
    if args.budget > n:
        ap.error(f"budget {args.budget} > number of assets {n}")
    if n > 20:
        print("Warning: >20 assets means a >20-qubit simulation; this will be slow.")

    _, mu, sigma = compute_stats(prices)

    # Daily returns are ~1e-3 in size, so a penalty of 1.0 would dominate everything.
    # Auto-scale lambda to the objective's magnitude unless the user sets it.
    penalty = args.penalty
    if penalty is None:
        penalty = 2 * (np.abs(mu).max() + args.q * np.abs(sigma).max())
    print(f"Assets ({n}): {tickers}")
    print(f"Days of returns: {len(prices) - 1} | q={args.q} B={args.budget} lambda={penalty:.6g}\n")

    qp = build_qubo(mu, sigma, args.q, args.budget, penalty)

    # Reference answers
    bf_x, bf_val = brute_force(mu, sigma, args.q, args.budget, penalty)
    cl_x, cl_val = solve_classical(qp)

    # QAOA, repeated with different seeds (this is the paper's "Monte Carlo" loop)
    results = []
    for r in range(args.runs):
        x, val = solve_qaoa(qp, reps=args.reps, shots=args.shots, seed=r)
        results.append((tuple(x), val))
        print(f"  QAOA run {r+1:>3}/{args.runs}: {x}  obj={val:.6f}")

    sols = pd.Series([s for s, _ in results]).value_counts()
    best_qaoa_x, best_qaoa_val = min(results, key=lambda t: t[1])
    success = np.mean([list(s) == bf_x for s, _ in results])

    print("\n" + "=" * 62)
    print(f"{'Method':<26}{'Portfolio':<20}{'Objective':>12}")
    print("-" * 62)
    print(f"{'Brute force':<26}{str(bf_x):<20}{bf_val:>12.6f}")
    print(f"{'NumPyMinimumEigensolver':<26}{str(cl_x):<20}{cl_val:>12.6f}")
    print(f"{'QAOA (best of runs)':<26}{str(list(best_qaoa_x)):<20}{best_qaoa_val:>12.6f}")
    print("=" * 62)
    print(f"QAOA success rate vs brute force: {success:.0%} over {args.runs} runs")
    print("QAOA solution frequencies:")
    for s, c in sols.items():
        print(f"  {list(s)}  x{c}")

    # Portfolio metrics for the QAOA pick (equal weights across selected assets)
    sel = np.array(best_qaoa_x, dtype=bool)
    if sel.any():
        w = np.zeros(n)
        w[sel] = 1 / sel.sum()
        ret = float(mu @ w)
        vol = float(np.sqrt(w @ sigma @ w))
        print("\nSelected assets:", [t for t, s in zip(tickers, sel) if s])
        print(f"Daily mean return: {ret:.6f} | Daily std: {vol:.6f}")
        print(f"Annualised (x252): return {ret*252:.2%}, volatility {vol*np.sqrt(252):.2%}")


if __name__ == "__main__":
    main()