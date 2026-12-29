import numpy as np
import pytest

from vqe_tfim.hamiltonian import (
    tfim, exact_ground_state, analytic_two_site_energy, site_operator,
)
from vqe_tfim.gates import X, Z


@pytest.mark.parametrize("n", [2, 3, 4, 5])
def test_hamiltonian_is_hermitian(n):
    H = tfim(n, J=1.0, h=0.7)
    diff = (H - H.conj().T)
    assert abs(diff).max() < 1e-12 if diff.nnz else True


def test_hamiltonian_shape():
    H = tfim(4)
    assert H.shape == (16, 16)


def test_site_operator_acts_on_correct_site():
    # Z on site 0 of a 2-site chain is diag(1, 1, -1, -1).
    Z0 = site_operator(Z, 0, 2).toarray()
    assert np.allclose(np.diag(Z0), [1, 1, -1, -1])
    # Z on site 1 is diag(1, -1, 1, -1).
    Z1 = site_operator(Z, 1, 2).toarray()
    assert np.allclose(np.diag(Z1), [1, -1, 1, -1])


def test_site_operator_rejects_bad_index():
    with pytest.raises(IndexError):
        site_operator(X, 3, 3)


@pytest.mark.parametrize("J, h", [(1.0, 1.0), (1.0, 0.3), (0.5, 2.0), (2.0, 0.0)])
def test_two_site_matches_analytic(J, h):
    H = tfim(2, J=J, h=h)
    E0, _ = exact_ground_state(H)
    assert E0 == pytest.approx(analytic_two_site_energy(J, h), abs=1e-10)


@pytest.mark.parametrize("n", [2, 3, 4, 5, 6])
def test_zero_field_ground_energy(n):
    # With h = 0 the ground state is ferromagnetic, with energy -(n-1) J.
    J = 1.3
    H = tfim(n, J=J, h=0.0)
    E0, _ = exact_ground_state(H)
    assert E0 == pytest.approx(-(n - 1) * J, abs=1e-10)


def test_zero_coupling_ground_energy():
    # With J = 0 the Hamiltonian is -h sum X_i, whose ground energy is -n h.
    n, h = 4, 0.8
    H = tfim(n, J=0.0, h=h)
    E0, _ = exact_ground_state(H)
    assert E0 == pytest.approx(-n * h, abs=1e-10)


def test_ground_state_is_normalized():
    H = tfim(5, J=1.0, h=1.0)
    _, psi0 = exact_ground_state(H)
    assert np.isclose(np.linalg.norm(psi0), 1.0, atol=1e-10)


def test_sparse_and_dense_agree_on_ground_energy():
    # n = 5 gives dim 32, which uses the dense path. Force ARPACK on the same
    # matrix and check that both routes agree.
    from scipy.sparse.linalg import eigsh
    H = tfim(5, J=1.0, h=0.9)
    E_dense, _ = exact_ground_state(H)
    E_arpack = eigsh(H, k=1, which="SA")[0][0]
    assert E_dense == pytest.approx(E_arpack, abs=1e-9)
