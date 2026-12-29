"""Quantum gates and their application to state tensors.

Conventions
-----------
* A state on n qubits is stored as a complex tensor of shape (2,)*n.
  Axis q corresponds to qubit q, and qubit 0 is the most significant bit
  when the tensor is flattened in C order.
* Rotations follow RX(t) = exp(-i t X / 2), and likewise for RY and RZ.
* Gates are never expanded into 2^n x 2^n matrices. A single-qubit gate is
  contracted directly against one axis, costing O(2^n) time.
"""

import numpy as np

# Pauli matrices
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
I2 = np.eye(2, dtype=complex)

# Hadamard, used in tests and for building |+> states
H_GATE = (X + Z) / np.sqrt(2)


def rx(theta: float) -> np.ndarray:
    """Return the 2x2 matrix exp(-i * theta * X / 2)."""
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)


def ry(theta: float) -> np.ndarray:
    """Return the 2x2 matrix exp(-i * theta * Y / 2)."""
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -s], [s, c]], dtype=complex)


def rz(theta: float) -> np.ndarray:
    """Return the 2x2 matrix exp(-i * theta * Z / 2). This matrix is diagonal."""
    return np.array(
        [[np.exp(-1j * theta / 2), 0], [0, np.exp(1j * theta / 2)]],
        dtype=complex,
    )


def apply_1q(psi: np.ndarray, U: np.ndarray, q: int) -> np.ndarray:
    """Apply a 2x2 unitary U to qubit q of the state tensor psi.

    The input array is not modified. A new array is returned.

    Parameters
    ----------
    psi : ndarray of shape (2,)*n
    U : ndarray of shape (2, 2)
    q : int
        Qubit index, 0 <= q < n.
    """
    n = psi.ndim
    if not 0 <= q < n:
        raise IndexError(f"qubit {q} out of range for {n}-qubit state")
    # Contract U's column index with axis q of psi. The new axis lands at 0.
    out = np.tensordot(U, psi, axes=([1], [q]))
    # Move the new axis back to position q.
    return np.moveaxis(out, 0, q)


def apply_cnot(psi: np.ndarray, c: int, t: int) -> np.ndarray:
    """Apply CNOT with control qubit c and target qubit t.

    The control = 1 subspace is sliced out, and the target axis within
    that slice is flipped. Removing the control axis shifts every later
    axis down by one, so the target index is adjusted when t > c.
    """
    n = psi.ndim
    if c == t:
        raise ValueError("control and target must be different qubits")
    if not (0 <= c < n and 0 <= t < n):
        raise IndexError("qubit index out of range")

    out = psi.copy()
    idx = [slice(None)] * n
    idx[c] = 1
    t_adj = t - 1 if t > c else t

    subspace = psi[tuple(idx)]
    out[tuple(idx)] = np.flip(subspace, axis=t_adj)
    return out
