"""
Prints every number the paper needs, from data.csv, on ONE consistent basis
(log returns, rf given, same covariance everywhere).

Run in the same folder as HighestSharpeQAQO.py:
    python paper_numbers.py --csv data.csv --rf 0.07 > paper_numbers.txt
"""
import argparse
import itertools

import numpy as np
from scipy.optimize import minimize

from HighestSharpeQAQO import load_prices


def stats(w, mu, S, rf):
    w = np.asarray(w, float)
    ret = float(mu @ w) * 252
    vol = float(np.sqrt(w @ S @ w)) * np.sqrt(252)
    return (ret - rf) / vol, ret, vol


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data.csv")
    ap.add_argument("--rf", type=float, default=0.07)
    ap.add_argument("--units", type=int, default=4)
    ap.add_argument("--samples", type=int, default=500)
    ap.add_argument("--cash", type=float, default=100000)
    args = ap.parse_args()
    np.set_printoptions(precision=12, suppress=False, linewidth=200)

    p = load_prices(args.csv)
    names = list(p.columns)
    n = len(names)
    r = np.log(p / p.shift(1)).dropna()
    mu, S = r.mean().values, r.cov().values

    print(f"PERIOD {p.index.min().date()} to {p.index.max().date()} | returns: {len(r)} | rf: {args.rf:.2%}")
    print(f"RF_DAILY {args.rf / 252:.12f}\n")
    print("TABLE I  mean daily log return")
    for nm, m in zip(names, mu):
        print(f"  {nm:<8}{m:.12f}   annual(x252) {m * 252:.2%}")
    print("\nTABLE II covariance (x1e-5)")
    print("          " + "".join(f"{nm:>10}" for nm in names))
    for nm, row in zip(names, S * 1e5):
        print(f"  {nm:<8}" + "".join(f"{v:>10.2f}" for v in row))
    print("\nannual vol per asset:",
          {nm: f"{np.sqrt(S[i, i] * 252):.2%}" for i, nm in enumerate(names)})

    print("\nTABLE IV  all equal-weight portfolios, ranked by Sharpe")
    rows = []
    for b in itertools.product([0, 1], repeat=n):
        if sum(b) == 0:
            continue
        w = np.array(b, float) / sum(b)
        rows.append((b,) + stats(w, mu, S, args.rf))
    rows.sort(key=lambda t: -t[1])
    for b, s, ret, vol in rows:
        print(f"  {str([nm for nm, x in zip(names, b) if x]):<42}"
              f"Sharpe {s:7.3f} | return {ret:7.2%} | vol {vol:6.2%}")

    print("\nBENCHMARKS")
    best = None
    rng0 = np.random.default_rng(0)
    for _ in range(40):
        res = minimize(lambda w: -stats(w, mu, S, args.rf)[0], rng0.dirichlet(np.ones(n)),
                       method="SLSQP", bounds=[(0, 1)] * n,
                       constraints={"type": "eq", "fun": lambda w: w.sum() - 1})
        if best is None or res.fun < best.fun:
            best = res
    wt = best.x
    s, ret, vol = stats(wt, mu, S, args.rf)
    print(f"  tangency (long-only SLSQP)  w={np.round(wt, 4)}  Sharpe {s:.3f} | return {ret:.2%} | vol {vol:.2%}")

    grid = [np.array(c, float) / args.units
            for c in itertools.product(range(args.units + 1), repeat=n) if sum(c) == args.units]
    gb = max(grid, key=lambda w: stats(w, mu, S, args.rf)[0])
    s, ret, vol = stats(gb, mu, S, args.rf)
    print(f"  grid optimum (step {1/args.units:.0%})  w={np.round(gb, 4)}  Sharpe {s:.3f} | return {ret:.2%} | vol {vol:.2%}")

    rng = np.random.default_rng(0)
    W = rng.random((args.samples, n))
    W /= W.sum(axis=1, keepdims=True)
    sh = np.array([stats(w, mu, S, args.rf)[0] for w in W])
    wb = W[sh.argmax()]
    s, ret, vol = stats(wb, mu, S, args.rf)
    print(f"  best of {args.samples} random (seed 0)  w={np.round(wb, 4)}  Sharpe {s:.3f} | return {ret:.2%} | vol {vol:.2%}")
    print(f"  allocation of {args.cash:,.0f}: " +
          ", ".join(f"{nm} {w * args.cash:,.0f}" for nm, w in zip(names, wb)))


if __name__ == "__main__":
    main()