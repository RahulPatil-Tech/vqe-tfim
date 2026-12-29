"""Parameter-shift gradients.

For a gate exp(-i theta G / 2) with G^2 = I, the derivative of the energy is

    dE/dtheta_k = [E(theta + pi/2 e_k) - E(theta - pi/2 e_k)] / 2

This is exact, not an approximation. It applies to RX, RY, and RZ, which are
the only parameterized gates in this project.
"""

import numpy as np
import scipy.sparse as sp

from .ansatz import energy


def partial_derivative(theta: np.ndarray, H: sp.spmatrix, n: int, L: int, k: int) -> float:
    """Return dE/dtheta_k using the parameter-shift rule.

    Costs two energy evaluations.
    """
    theta = np.asarray(theta, dtype=float)
    shift = np.zeros_like(theta)
    shift[k] = np.pi / 2
    e_plus = energy(theta + shift, H, n, L)
    e_minus = energy(theta - shift, H, n, L)
    return 0.5 * (e_plus - e_minus)


def parameter_shift_grad(theta: np.ndarray, H: sp.spmatrix, n: int, L: int) -> np.ndarray:
    """Return the full gradient vector. Costs 2 * len(theta) energy evaluations."""
    theta = np.asarray(theta, dtype=float)
    return np.array(
        [partial_derivative(theta, H, n, L, k) for k in range(theta.size)],
        dtype=float,
    )
