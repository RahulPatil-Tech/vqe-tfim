"""Transverse-field Ising model on an open chain.

    H = -J * sum_{i=0}^{n-2} Z_i Z_{i+1}  -  h * sum_{i=0}^{n-1} X_i

The Hamiltonian is built as a scipy.sparse CSR matrix. Each term is a
Kronecker product of a single-site operator with identities, which keeps the
memory footprint proportional to the number of nonzeros.
"""

from typing import Tuple

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh

from .gates import X, Z

# Below this dimension, dense diagonalization is faster and more robust
# than ARPACK.
_DENSE_CUTOFF = 256


def site_operator(P: np.ndarray, i: int, n: int) -> sp.csr_matrix:
    """Return the operator P acting on site i of an n-site chain.

    Identity acts on every other site. The result has shape (2^n, 2^n).
    """
    if not 0 <= i < n:
        raise IndexError(f"site {i} out of range for {n} sites")
    left = sp.identity(2**i, dtype=complex, format="csr")
    right = sp.identity(2 ** (n - i - 1), dtype=complex, format="csr")
    middle = sp.csr_matrix(P, dtype=complex)
    return sp.kron(sp.kron(left, middle, format="csr"), right, format="csr")


def tfim(n: int, J: float = 1.0, h: float = 1.0, check: bool = True) -> sp.csr_matrix:
    """Build the open-chain TFIM Hamiltonian on n sites.

    Parameters
    ----------
    n : int
        Number of sites (qubits). Must be at least 2.
    J : float
        Ising coupling. Positive J favors aligned neighbors.
    h : float
        Transverse field strength.
    check : bool
        If True, verify that the result is Hermitian to 1e-12.

    Returns
    -------
    scipy.sparse.csr_matrix of shape (2^n, 2^n), dtype complex.
    """
    if n < 2:
        raise ValueError("the chain needs at least 2 sites")

    dim = 2**n
    H = sp.csr_matrix((dim, dim), dtype=complex)

    for i in range(n - 1):
        zz = site_operator(Z, i, n) @ site_operator(Z, i + 1, n)
        H = H - J * zz

    for i in range(n):
        H = H - h * site_operator(X, i, n)

    H = H.tocsr()

    if check:
        diff = (H - H.conj().T).tocsr()
        err = float(np.abs(diff.data).max()) if diff.nnz else 0.0
        if err > 1e-12:
            raise ValueError(f"Hamiltonian is not Hermitian (error {err:.2e})")
    return H


def exact_ground_state(H: sp.spmatrix) -> Tuple[float, np.ndarray]:
    """Return (E0, psi0) for the lowest eigenpair of H.

    Small matrices use dense eigh. Larger ones use ARPACK with which="SA".
    The state's global phase is arbitrary, so compare states only through
    |<a|b>|^2.
    """
    dim = H.shape[0]
    if dim <= _DENSE_CUTOFF:
        dense = H.toarray() if sp.issparse(H) else np.asarray(H)
        evals, evecs = np.linalg.eigh(dense)
        return float(evals[0]), evecs[:, 0]

    vals, vecs = eigsh(H, k=1, which="SA")
    return float(vals[0]), vecs[:, 0]


def analytic_two_site_energy(J: float, h: float) -> float:
    """Exact ground-state energy of the two-site open chain.

    In the parity sector X0 X1 = +1, the Hamiltonian reduces to the 2x2 matrix
    [[-J, -2h], [-2h, J]], which has eigenvalues +/- sqrt(J^2 + 4 h^2). The
    other sector contributes only -J and +J, which are never lower.
    """
    return float(-np.sqrt(J**2 + 4.0 * h**2))
