"""
QAOA portfolio optimisation with binary-encoded WEIGHTS (real assets only).

Each stock i gets an integer number of "units" u_i, written in k bits.
With L units in total, the weight is w_i = u_i / L and sum(u_i) must equal L.
Example: 4 stocks, L=4, k=3  ->  12 qubits, weights in steps of 25%.

QUBO (in the bits x):   min  -mu^T w + q * w^T Sigma w + lam * (sum(w) - 1)^2
with w = A x, so it has the same form as the equal-weight QUBO and works with
the same QAOA settings (reps=3, COBYLA).

Put this file in the same folder as HighestSharpeQAQO.py (it reuses load_prices
and solve_qaoa from there).

Usage:
  python weights_qaoa.py --csv data.csv --rf 0.07
  python weights_qaoa.py --csv data.csv --rf 0.07 --units 4 --bits 3 --runs 3
"""
import argparse
import itertools

import numpy as np
from scipy.optimize import minimize

from qiskit_optimization import QuadraticProgram
from qiskit_optimization.algorithms import MinimumEigenOptimizer
from qiskit_algorithms import NumPyMinimumEigensolver

from HighestSharpeQAQO import load_prices, solve_qaoa   # your existing helpers


def log_stats(prices):
    r = np.log(prices / prices.shift(1)).dropna()      # log returns, as in the paper
    return r.mean().values, r.cov().values


def encoding_matrix(n, bits, units):
    """A (n x n*bits): w = A @ x, bit b of asset i has value 2^b / units."""
    A = np.zeros((n, n * bits))
    for i in range(n):
        for b in range(bits):
            A[i, i * bits + b] = (2 ** b) / units
    return A


def build_qubo(mu, sigma, A, q, lam):
    ones = np.ones(A.shape[0])
    quad = q * A.T @ sigma @ A + lam * np.outer(A.T @ ones, A.T @ ones)
    lin = -A.T @ mu - 2 * lam * (A.T @ ones)
    qp = QuadraticProgram("weights_qubo")
    for j in range(A.shape[1]):
        qp.binary_var(f"x{j}")
    qp.minimize(constant=lam, linear=lin, quadratic=quad)
    return qp


def sharpe(w, mu, sigma, rf, periods=252):
    w = np.asarray(w, float)
    ret = float(mu @ w) * periods
    vol = float(np.sqrt(w @ sigma @ w)) * np.sqrt(periods)
    return (ret - rf) / vol, ret, vol


def grid_portfolios(n, units):
    """All weight vectors with weights in multiples of 1/units that sum to 1."""
    for c in itertools.product(range(units + 1), repeat=n):
        if sum(c) == units:
            yield np.array(c, float) / units


def tangency(mu, sigma, rf, periods=252):
    n = len(mu)
    f = lambda w: -sharpe(w, mu, sigma, rf)[0]
    best = None
    for _ in range(30):
        r = minimize(f, np.random.dirichlet(np.ones(n)), method="SLSQP",
                     bounds=[(0, 1)] * n,
                     constraints={"type": "eq", "fun": lambda w: w.sum() - 1})
        if best is None or r.fun < best.fun:
            best = r
    return best.x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--rf", type=float, default=0.07)
    ap.add_argument("--units", type=int, default=4, help="L: weight step = 1/L")
    ap.add_argument("--bits", type=int, default=3, help="bits per asset (2^bits > units)")
    ap.add_argument("--qs", type=float, nargs="+", default=[0.5, 1, 2, 5, 10],
                    help="risk-aversion values to sweep")
    ap.add_argument("--penalty-mult", type=float, default=10.0)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--shots", type=int, default=1000)
    ap.add_argument("--runs", type=int, default=3)
    args = ap.parse_args()

    prices = load_prices(args.csv)
    tickers = list(prices.columns)
    n = len(tickers)
    mu, sigma = log_stats(prices)
    A = encoding_matrix(n, args.bits, args.units)
    print(f"Assets: {tickers} | qubits: {n * args.bits} | weight step: {1/args.units:.0%} "
          f"| rf={args.rf:.2%} | days: {len(prices) - 1}\n")

    cands = {}   # weight tuple -> (sharpe, ret, vol)
    for q in args.qs:
        lam = args.penalty_mult * 2 * (np.abs(mu).max() + q * np.abs(sigma).max())
        qp = build_qubo(mu, sigma, A, q, lam)
        exact = MinimumEigenOptimizer(NumPyMinimumEigensolver()).solve(qp)
        w_exact = A @ np.array(exact.x)
        for r in range(args.runs):
            x, _ = solve_qaoa(qp, reps=args.reps, shots=args.shots, seed=r)
            w = A @ np.array(x)
            ok = abs(w.sum() - 1) < 1e-9
            tag = "feasible" if ok else f"infeasible (sum={w.sum():.2f})"
            print(f"  q={q:<5} run {r}: w={np.round(w, 2)} {tag} "
                  f"| exact MV w={np.round(w_exact, 2)}")
            if ok:
                cands[tuple(np.round(w, 6))] = sharpe(w, mu, sigma, args.rf)

    if not cands:
        raise SystemExit("QAOA returned no feasible portfolio; raise --penalty-mult or --runs.")
    best = max(cands, key=lambda w: cands[w][0])
    grid = sorted(grid_portfolios(n, args.units), key=lambda w: -sharpe(w, mu, sigma, args.rf)[0])
    wt = tangency(mu, sigma, args.rf)

    def show(title, w):
        s, r, v = sharpe(w, mu, sigma, args.rf)
        print(f"{title:<34}{dict(zip(tickers, np.round(w, 3)))}  "
              f"Sharpe {s:.3f} | return {r:.2%} | vol {v:.2%}")

    print("\n" + "=" * 70)
    show("QAOA best (grid weights)", np.array(best))
    show("Exhaustive grid optimum", grid[0])
    show("Continuous tangency (SLSQP)", wt)
    print("=" * 70)
    print("QAOA pick equals grid optimum." if np.allclose(best, grid[0])
          else "QAOA pick differs from the grid optimum.")


if __name__ == "__main__":
    main()