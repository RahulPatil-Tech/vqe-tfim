import numpy as np
import pytest

from vqe_tfim.entanglement import schmidt_values, entanglement_entropy
from vqe_tfim.state import zero_state, flatten
from vqe_tfim.gates import apply_1q, apply_cnot, H_GATE


def bell_state():
    psi = zero_state(2)
    psi = apply_1q(psi, H_GATE, 0)
    psi = apply_cnot(psi, 0, 1)
    return flatten(psi)


def test_product_state_has_zero_entropy():
    psi = flatten(zero_state(4))
    assert entanglement_entropy(psi, 4, cut=2) == pytest.approx(0.0, abs=1e-12)


def test_bell_state_entropy_is_ln2():
    psi = bell_state()
    assert entanglement_entropy(psi, 2, cut=1) == pytest.approx(np.log(2), abs=1e-12)


def test_ghz_state_entropy_is_ln2_at_any_cut():
    # GHZ = (|000> + |111>) / sqrt(2). Every bipartition has entropy ln 2.
    psi = np.zeros(8, dtype=complex)
    psi[0] = psi[7] = 1 / np.sqrt(2)
    for cut in (1, 2):
        assert entanglement_entropy(psi, 3, cut=cut) == pytest.approx(np.log(2), abs=1e-12)


def test_schmidt_values_sum_of_squares_is_one():
    rng = np.random.default_rng(0)
    v = rng.normal(size=16) + 1j * rng.normal(size=16)
    v /= np.linalg.norm(v)
    s = schmidt_values(v, 4, cut=2)
    assert np.sum(s**2) == pytest.approx(1.0, abs=1e-12)


def test_invalid_cut_raises():
    with pytest.raises(ValueError):
        schmidt_values(flatten(zero_state(3)), 3, cut=0)
    with pytest.raises(ValueError):
        schmidt_values(flatten(zero_state(3)), 3, cut=3)
