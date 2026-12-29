"""Entanglement diagnostics for pure states.

For a pure state |psi> on qubits split into A (the first `cut` qubits) and B
(the rest), reshape the state into a matrix M of shape (2^cut, 2^(n-cut)).
The singular values s_i of M are the Schmidt coefficients, and the reduced
density matrix of A has eigenvalues s_i^2.
"""

import numpy as np

from .state import flatten


def schmidt_values(psi: np.ndarray, n: int, cut: int) -> np.ndarray:
    """Return the Schmidt coefficients across the bipartition after qubit cut-1.

    Parameters
    ----------
    psi : array_like of length 2^n (flat) or shape (2,)*n
    n : int
    cut : int
        Number of qubits in subsystem A, 1 <= cut <= n-1.

    Returns
    -------
    ndarray of singular values in descending order.
    """
    if not 1 <= cut <= n - 1:
        raise ValueError(f"cut must satisfy 1 <= cut <= {n - 1}")
    vec = flatten(np.asarray(psi))
    if vec.size != 2**n:
        raise ValueError(f"state has {vec.size} amplitudes, expected {2**n}")
    M = vec.reshape(2**cut, 2 ** (n - cut))
    return np.linalg.svd(M, compute_uv=False)


def entanglement_entropy(psi: np.ndarray, n: int, cut: int = None) -> float:
    """Von Neumann entropy of the reduced state on the first `cut` qubits.

    Defaults to the middle bond. The result is in nats. Divide by ln(2) to
    get bits.
    """
    if cut is None:
        cut = n // 2
    s = schmidt_values(psi, n, cut)
    p = s**2
    total = p.sum()
    if total <= 0:
        raise ValueError("state has zero norm")
    p = p / total
    p = p[p > 1e-14]
    return float(-np.sum(p * np.log(p)))
