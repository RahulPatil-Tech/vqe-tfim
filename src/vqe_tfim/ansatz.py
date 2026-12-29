"""Hardware-efficient variational ansatz and energy evaluation.

One layer consists of RY and RZ rotations on every qubit, followed by a CNOT
ladder 0->1, 1->2, ..., (n-2)->(n-1). With L layers the parameter vector has
length 2 n L, ordered by layer, then by qubit, with RY before RZ.
"""

import warnings

import numpy as np
import scipy.sparse as sp

from .gates import apply_1q, apply_cnot, ry, rz
from .state import zero_state, flatten


def n_params(n: int, L: int) -> int:
    """Number of variational parameters for n qubits and L layers."""
    return 2 * n * L


def ansatz_state(theta: np.ndarray, n: int, L: int) -> np.ndarray:
    """Prepare the ansatz state and return it as a flat complex vector.

    Parameters
    ----------
    theta : array_like of length 2 n L
    n : int
        Number of qubits.
    L : int
        Number of layers.

    Returns
    -------
    ndarray of shape (2^n,)
    """
    theta = np.asarray(theta, dtype=float)
    expected = n_params(n, L)
    if theta.shape != (expected,):
        raise ValueError(f"theta must have length {expected}, got shape {theta.shape}")

    psi = zero_state(n)
    k = 0
    for _ in range(L):
        for q in range(n):
            psi = apply_1q(psi, ry(theta[k]), q)
            k += 1
            psi = apply_1q(psi, rz(theta[k]), q)
            k += 1
        for q in range(n - 1):
            psi = apply_cnot(psi, q, q + 1)
    return flatten(psi)


def energy(theta: np.ndarray, H: sp.spmatrix, n: int, L: int) -> float:
    """Return the real part of <psi(theta)|H|psi(theta)>.

    A warning is emitted if the imaginary part exceeds 1e-10, since that
    usually indicates a non-Hermitian Hamiltonian.
    """
    psi = ansatz_state(theta, n, L)
    e = np.vdot(psi, H @ psi)
    if abs(e.imag) > 1e-10:
        warnings.warn(f"energy has non-negligible imaginary part {e.imag:.2e}")
    return float(e.real)
