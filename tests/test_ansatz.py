import numpy as np
import pytest

from vqe_tfim.ansatz import ansatz_state, energy, n_params
from vqe_tfim.gradients import parameter_shift_grad
from vqe_tfim.hamiltonian import tfim


def test_n_params_formula():
    assert n_params(4, 3) == 24


@pytest.mark.parametrize("n, L", [(2, 1), (3, 2), (4, 3)])
def test_zero_angles_give_all_zero_state(n, L):
    psi = ansatz_state(np.zeros(n_params(n, L)), n, L)
    expected = np.zeros(2**n, dtype=complex)
    expected[0] = 1.0
    assert np.allclose(psi, expected, atol=1e-12)


@pytest.mark.parametrize("n", [2, 3, 4, 5])
def test_zero_angles_energy_is_ferromagnetic(n):
    # |0...0> has every Z_i Z_{i+1} = +1 and no X contribution, so E = -(n-1) J.
    J = 1.0
    H = tfim(n, J=J, h=1.0)
    e = energy(np.zeros(n_params(n, 2)), H, n, 2)
    assert e == pytest.approx(-(n - 1) * J, abs=1e-12)


@pytest.mark.parametrize("n, L", [(2, 1), (3, 2)])
def test_state_is_normalized_for_random_angles(n, L):
    rng = np.random.default_rng(42)
    for _ in range(5):
        theta = rng.uniform(0, 2 * np.pi, n_params(n, L))
        psi = ansatz_state(theta, n, L)
        assert np.isclose(np.linalg.norm(psi), 1.0, atol=1e-12)


def test_wrong_length_raises():
    with pytest.raises(ValueError):
        ansatz_state(np.zeros(5), n=2, L=1)  # needs 4


def test_energy_is_real_and_bounded_below_by_exact():
    from vqe_tfim.hamiltonian import exact_ground_state
    n, L = 3, 2
    H = tfim(n, J=1.0, h=1.0)
    E0, _ = exact_ground_state(H)
    rng = np.random.default_rng(7)
    for _ in range(10):
        theta = rng.uniform(0, 2 * np.pi, n_params(n, L))
        e = energy(theta, H, n, L)
        assert isinstance(e, float)
        assert e >= E0 - 1e-10  # variational principle


def test_parameter_shift_matches_central_finite_difference():
    n, L = 2, 2
    H = tfim(n, J=1.0, h=0.8)
    rng = np.random.default_rng(3)
    theta = rng.uniform(0, 2 * np.pi, n_params(n, L))

    g_ps = parameter_shift_grad(theta, H, n, L)

    eps = 1e-6
    g_fd = np.zeros_like(theta)
    for k in range(theta.size):
        tp = theta.copy(); tp[k] += eps
        tm = theta.copy(); tm[k] -= eps
        g_fd[k] = (energy(tp, H, n, L) - energy(tm, H, n, L)) / (2 * eps)

    assert np.allclose(g_ps, g_fd, atol=1e-6)
