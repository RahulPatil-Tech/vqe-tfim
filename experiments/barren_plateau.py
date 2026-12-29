"""Estimate how the variance of an energy gradient shrinks with qubit count.

For each n, sample random parameter vectors uniformly in [0, 2 pi) and
compute dE/dtheta_0 with the parameter-shift rule. The variance of these
samples is expected to decay roughly as 2^(-n) for deep random circuits.
The script fits log2(variance) against n and reports the slope.

Example
-------
    python experiments/barren_plateau.py --n-values 4 6 8 --samples 300 --plot
"""

import argparse
import csv
import os

import numpy as np

from vqe_tfim import tfim, n_params, partial_derivative


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n-values", type=int, nargs="+", default=[4, 6, 8])
    p.add_argument("--L", type=int, default=2)
    p.add_argument("--J", type=float, default=1.0)
    p.add_argument("--h", type=float, default=1.0)
    p.add_argument("--samples", type=int, default=300)
    p.add_argument("--param-index", type=int, default=0,
                   help="which parameter's gradient to sample")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results/barren_plateau.csv")
    p.add_argument("--plot", action="store_true", help="save a PNG next to the CSV")
    return p.parse_args()


def gradient_variance(n, L, J, h, samples, k, rng):
    """Return (variance, mean) of dE/dtheta_k over random initial points."""
    H = tfim(n, J=J, h=h)
    P = n_params(n, L)
    grads = np.empty(samples)
    for s in range(samples):
        theta = rng.uniform(0.0, 2.0 * np.pi, P)
        grads[s] = partial_derivative(theta, H, n, L, k)
    return float(np.var(grads)), float(np.mean(grads))


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    rows = []
    for n in args.n_values:
        var, mean = gradient_variance(n, args.L, args.J, args.h,
                                      args.samples, args.param_index, rng)
        rows.append({"n": n, "L": args.L, "variance": var, "mean": mean,
                     "log2_variance": np.log2(var) if var > 0 else float("nan")})
        print(f"n={n:2d}  Var[dE/dtheta]={var:.4e}  mean={mean: .4e}")

    ns = np.array([r["n"] for r in rows], dtype=float)
    lv = np.array([r["log2_variance"] for r in rows], dtype=float)
    valid = np.isfinite(lv)
    if valid.sum() >= 2:
        slope, intercept = np.polyfit(ns[valid], lv[valid], 1)
        print(f"fit: log2(Var) ~ {slope:.3f} * n + {intercept:.3f}")
    else:
        slope = float("nan")
        print("not enough valid points to fit a slope")

    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["n", "L", "variance", "mean", "log2_variance"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {args.out}  (fitted slope {slope:.3f})")

    if args.plot:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.semilogy(ns, [r["variance"] for r in rows], "o-")
        ax.set_xlabel("number of qubits n")
        ax.set_ylabel("Var[dE/dtheta]")
        ax.set_title(f"Barren plateau check (L={args.L})")
        ax.grid(True, which="both", alpha=0.3)
        png = os.path.splitext(args.out)[0] + ".png"
        fig.tight_layout()
        fig.savefig(png, dpi=150)
        print(f"wrote {png}")


if __name__ == "__main__":
    main()
