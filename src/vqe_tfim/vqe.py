"""Run VQE with several SciPy optimizers and several random starts.

A single optimizer run tells you very little about an energy landscape that
can contain many local minima, so `run_vqe` restarts from several random
initial points and keeps the best one. It also records every start's final
energy, which makes the spread visible.
"""

from dataclasses import dataclass, field, asdict
from typing import Optional, List

import numpy as np
import scipy.sparse as sp
from scipy.optimize import minimize

from .ansatz import energy, n_params
from .gradients import parameter_shift_grad

GRADIENT_METHODS = frozenset({"BFGS", "L-BFGS-B"})
SUPPORTED_METHODS = frozenset({"BFGS", "L-BFGS-B", "COBYLA", "Nelder-Mead"})
INIT_MODES = frozenset({"uniform", "small"})


@dataclass
class VQEResult:
    """Outcome of a multi-start VQE run."""

    energy: float
    theta: np.ndarray
    nfev: int
    njev: int
    converged: bool
    method: str
    n_starts: int
    seed: Optional[int]
    all_energies: List[float] = field(default_factory=list)

    def to_dict(self) -> dict:
        """Return a flat dictionary suitable for CSV or JSON output."""
        d = asdict(self)
        d["theta"] = self.theta.tolist()
        d["all_energies"] = list(self.all_energies)
        return d


class _Counter:
    """Counts energy and gradient calls made through the optimizer."""

    def __init__(self):
        self.nfev = 0
        self.njev = 0


def _initial_theta(rng: np.random.Generator, P: int, init: str) -> np.ndarray:
    if init == "uniform":
        return rng.uniform(0.0, 2.0 * np.pi, P)
    if init == "small":
        return rng.uniform(-0.1, 0.1, P)
    raise ValueError(f"unknown init mode {init!r}")


def run_vqe(
    H: sp.spmatrix,
    n: int,
    L: int,
    method: str = "BFGS",
    n_starts: int = 5,
    seed: Optional[int] = None,
    maxiter: int = 500,
    init: str = "uniform",
) -> VQEResult:
    """Minimize the ansatz energy from several random starts.

    Parameters
    ----------
    H : sparse Hamiltonian on n qubits
    n : int
    L : int
        Number of ansatz layers.
    method : str
        One of "BFGS", "L-BFGS-B", "COBYLA", "Nelder-Mead".
        BFGS and L-BFGS-B use the parameter-shift gradient. The others
        use energy values only.
    n_starts : int
        Number of independent random initializations.
    seed : int or None
        Seed for the random initial points. Fix it for reproducibility.
    maxiter : int
        Iteration limit passed to each SciPy run.
    init : str
        "uniform" draws from [0, 2 pi). "small" draws from [-0.1, 0.1].

    Returns
    -------
    VQEResult
    """
    if method not in SUPPORTED_METHODS:
        raise ValueError(f"method must be one of {sorted(SUPPORTED_METHODS)}")
    if init not in INIT_MODES:
        raise ValueError(f"init must be one of {sorted(INIT_MODES)}")
    if n_starts < 1:
        raise ValueError("n_starts must be at least 1")

    rng = np.random.default_rng(seed)
    P = n_params(n, L)
    counter = _Counter()

    def fun(theta):
        counter.nfev += 1
        return energy(theta, H, n, L)

    def jac(theta):
        counter.njev += 1
        return parameter_shift_grad(theta, H, n, L)

    use_jac = method in GRADIENT_METHODS

    best = None
    all_energies: List[float] = []
    for _ in range(n_starts):
        theta0 = _initial_theta(rng, P, init)
        res = minimize(
            fun,
            theta0,
            method=method,
            jac=jac if use_jac else None,
            options={"maxiter": maxiter},
        )
        all_energies.append(float(res.fun))
        if best is None or res.fun < best.fun:
            best = res

    return VQEResult(
        energy=float(best.fun),
        theta=np.asarray(best.x, dtype=float),
        nfev=counter.nfev,
        njev=counter.njev,
        converged=bool(best.success),
        method=method,
        n_starts=n_starts,
        seed=seed,
        all_energies=all_energies,
    )
