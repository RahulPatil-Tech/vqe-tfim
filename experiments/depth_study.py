"""Measure how the best VQE error changes with ansatz depth.

Example
-------
    python experiments/depth_study.py --n 4 --depths 1 2 3 4 --starts 10
"""

import argparse
import csv
import os
import time

from vqe_tfim import tfim, exact_ground_state, run_vqe, n_params


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=4, help="number of sites")
    p.add_argument("--J", type=float, default=1.0)
    p.add_argument("--h", type=float, default=1.0)
    p.add_argument("--depths", type=int, nargs="+", default=[1, 2, 3, 4])
    p.add_argument("--method", default="BFGS")
    p.add_argument("--starts", type=int, default=5)
    p.add_argument("--maxiter", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results/depth_study.csv")
    return p.parse_args()


def main():
    args = parse_args()
    H = tfim(args.n, J=args.J, h=args.h)
    E_exact, _ = exact_ground_state(H)
    print(f"n={args.n}  J={args.J}  h={args.h}  exact E0={E_exact:.10f}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fields = ["n", "L", "n_params", "method", "starts", "E_exact",
              "E_vqe", "rel_error", "nfev", "njev", "converged", "seconds"]

    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for L in args.depths:
            t0 = time.time()
            res = run_vqe(
                H, n=args.n, L=L, method=args.method,
                n_starts=args.starts, seed=args.seed + L, maxiter=args.maxiter,
            )
            elapsed = time.time() - t0
            rel = abs(res.energy - E_exact) / abs(E_exact)
            row = {
                "n": args.n, "L": L, "n_params": n_params(args.n, L),
                "method": args.method, "starts": args.starts,
                "E_exact": E_exact, "E_vqe": res.energy, "rel_error": rel,
                "nfev": res.nfev, "njev": res.njev,
                "converged": res.converged, "seconds": round(elapsed, 3),
            }
            writer.writerow(row)
            print(f"L={L:2d}  E_vqe={res.energy: .8f}  rel_err={rel:.3e}  nfev={res.nfev}")

    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
