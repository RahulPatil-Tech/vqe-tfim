"""Compare SciPy optimizers on the same Hamiltonian and the same random seeds.

Every method receives the same list of starting points, so differences in the
output come from the optimizer and not from the luck of the draw.

Example
-------
    python experiments/optimizer_compare.py --n 4 --L 2 --starts 10
"""

import argparse
import csv
import os
import time

import numpy as np

from vqe_tfim import tfim, exact_ground_state, run_vqe
from vqe_tfim.vqe import SUPPORTED_METHODS


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=4)
    p.add_argument("--L", type=int, default=2)
    p.add_argument("--J", type=float, default=1.0)
    p.add_argument("--h", type=float, default=1.0)
    p.add_argument("--starts", type=int, default=10)
    p.add_argument("--maxiter", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--methods", nargs="+", default=sorted(SUPPORTED_METHODS))
    p.add_argument("--out", default="results/optimizer_compare.csv")
    return p.parse_args()


def main():
    args = parse_args()
    H = tfim(args.n, J=args.J, h=args.h)
    E_exact, _ = exact_ground_state(H)
    print(f"n={args.n}  L={args.L}  exact E0={E_exact:.10f}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fields = ["method", "best_energy", "rel_error", "median_rel_error",
              "success_rate", "nfev", "njev", "seconds"]

    rows = []
    for method in args.methods:
        t0 = time.time()
        res = run_vqe(H, n=args.n, L=args.L, method=method,
                      n_starts=args.starts, seed=args.seed, maxiter=args.maxiter)
        elapsed = time.time() - t0

        errs = np.abs(np.array(res.all_energies) - E_exact) / abs(E_exact)
        success = float(np.mean(errs < 1e-3))
        row = {
            "method": method,
            "best_energy": res.energy,
            "rel_error": abs(res.energy - E_exact) / abs(E_exact),
            "median_rel_error": float(np.median(errs)),
            "success_rate": success,
            "nfev": res.nfev,
            "njev": res.njev,
            "seconds": round(elapsed, 3),
        }
        rows.append(row)
        print(f"{method:12s} best_rel_err={row['rel_error']:.3e}  "
              f"median={row['median_rel_error']:.3e}  success={success:.2f}  "
              f"nfev={res.nfev}")

    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
