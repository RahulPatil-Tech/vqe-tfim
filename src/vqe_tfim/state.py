"""Helpers for creating and inspecting n-qubit state vectors."""

from typing import Sequence

import numpy as np


def zero_state(n: int) -> np.ndarray:
    """Return |0...0> as a tensor of shape (2,)*n."""
    if n < 1:
        raise ValueError("n must be at least 1")
    psi = np.zeros((2,) * n, dtype=complex)
    psi[(0,) * n] = 1.0
    return psi


def basis_state(bits: Sequence[int]) -> np.ndarray:
    """Return the computational basis state |b_0 b_1 ... b_{n-1}>.

    Example: basis_state([1, 0]) is |10>, which is flat index 2.
    """
    bits = tuple(int(b) for b in bits)
    if any(b not in (0, 1) for b in bits):
        raise ValueError("bits must be 0 or 1")
    psi = np.zeros((2,) * len(bits), dtype=complex)
    psi[bits] = 1.0
    return psi


def flatten(psi: np.ndarray) -> np.ndarray:
    """Return the state as a flat vector of length 2^n."""
    return psi.reshape(-1)


def to_tensor(vec: np.ndarray, n: int) -> np.ndarray:
    """Reshape a flat vector of length 2^n to a (2,)*n tensor."""
    if vec.size != 2**n:
        raise ValueError(f"expected length {2**n}, got {vec.size}")
    return vec.reshape((2,) * n)


def norm_check(psi: np.ndarray, tol: float = 1e-10) -> None:
    """Raise ValueError if the state is not normalized to within tol."""
    norm = np.linalg.norm(psi)
    if abs(norm - 1.0) > tol:
        raise ValueError(f"state norm is {norm}, expected 1 within {tol}")
