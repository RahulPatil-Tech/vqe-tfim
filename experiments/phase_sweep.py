"""Sweep the transverse field h across the critical point and record:

* the exact ground-state energy
* the best VQE energy and its relative error
* the fidelity |<psi_exact|psi_vqe>|^2
* the middle-bond entanglement entropy of the exact ground state

Example
-------
    python experiments/phase_sweep.py --n 6 --L 2 --h-min 0.2 --h-max 2.0 --steps 37
"""

import argparse
import csv
import os

import numpy as np

from vqe_tfim import (
    tfim, exact_ground_state, run_vqe, ansatz_state, entanglement_entropy,
)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=6)
    p.add_argument("--L", type=int, default=2)
    p.add_argument("--J", type=float, default=1.0)
    p.add_argument("--h-min", type=float, default=0.2)
    p.add_argument("--h-max", type=float, default=2.0)
    p.add_argument("--steps", type=int, default=37)
    p.add_argument("--starts", type=int, default=8)
    p.add_argument("--method", default="BFGS")
    p.add_argument("--maxiter", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results/phase_sweep.csv")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    h_values = np.linspace(args.h_min, args.h_max, args.steps)
    fields = ["h_over_J", "E_exact", "E_vqe", "rel_error", "fidelity", "entropy"]

    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        for i, h in enumerate(h_values):
            ratio = h / args.J
            H = tfim(args.n, J=args.J, h=h)
            E_exact, psi_exact = exact_ground_state(H)

            res = run_vqe(
                H, n=args.n, L=args.L, method=args.method,
                n_starts=args.starts, seed=args.seed + i, maxiter=args.maxiter,
            )
            psi_vqe = ansatz_state(res.theta, args.n, args.L)

            rel_error = abs(res.energy - E_exact) / abs(E_exact)
            fidelity = float(abs(np.vdot(psi_exact, psi_vqe)) ** 2)
            entropy = entanglement_entropy(psi_exact, args.n)

            writer.writerow({
                "h_over_J": ratio, "E_exact": E_exact, "E_vqe": res.energy,
                "rel_error": rel_error, "fidelity": fidelity, "entropy": entropy,
            })
            print(f"h/J={ratio:5.2f}  rel_err={rel_error:.3e}  "
                  f"fid={fidelity:.4f}  S={entropy:.4f}")

    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
