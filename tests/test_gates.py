import numpy as np
import pytest

from vqe_tfim.gates import rx, ry, rz, apply_1q, apply_cnot, H_GATE, X
from vqe_tfim.state import zero_state, basis_state, flatten


@pytest.mark.parametrize("gate", [rx, ry, rz])
@pytest.mark.parametrize("theta", [0.0, 0.3, np.pi / 2, np.pi, 2.7])
def test_rotations_are_unitary(gate, theta):
    U = gate(theta)
    assert np.allclose(U.conj().T @ U, np.eye(2), atol=1e-12)


def test_rx_pi_flips_zero_up_to_phase():
    psi = apply_1q(zero_state(1), rx(np.pi), 0)
    amp = flatten(psi)
    # RX(pi)|0> = -i|1>
    assert np.isclose(abs(amp[0]), 0.0, atol=1e-12)
    assert np.isclose(abs(amp[1]), 1.0, atol=1e-12)


def test_rotation_at_zero_is_identity():
    for gate in (rx, ry, rz):
        assert np.allclose(gate(0.0), np.eye(2))


def test_apply_1q_does_not_mutate_input():
    psi = zero_state(3)
    before = psi.copy()
    apply_1q(psi, H_GATE, 1)
    assert np.array_equal(psi, before)


def test_apply_1q_preserves_norm():
    rng = np.random.default_rng(1)
    psi = zero_state(4)
    for q in range(4):
        psi = apply_1q(psi, ry(rng.uniform(0, 2 * np.pi)), q)
        psi = apply_1q(psi, rz(rng.uniform(0, 2 * np.pi)), q)
    assert np.isclose(np.linalg.norm(psi), 1.0, atol=1e-12)


def test_apply_1q_targets_the_right_qubit():
    # X on qubit 1 of |00> gives |01>, which is flat index 1.
    psi = apply_1q(zero_state(2), X, 1)
    assert np.isclose(flatten(psi)[1], 1.0)


def test_bell_state():
    psi = zero_state(2)
    psi = apply_1q(psi, H_GATE, 0)
    psi = apply_cnot(psi, 0, 1)
    amp = flatten(psi)
    expected = np.array([1, 0, 0, 1]) / np.sqrt(2)
    assert np.allclose(amp, expected, atol=1e-12)


@pytest.mark.parametrize(
    "control_bits, target_bits, expected_index",
    [
        ([0, 0], None, 0),   # control 0: nothing flips
        ([0, 1], None, 1),   # control 0 again: nothing flips
        ([1, 0], None, 3),   # control 1: |10> -> |11>
        ([1, 1], None, 2),   # control 1: |11> -> |10>
    ],
)
def test_cnot_truth_table(control_bits, target_bits, expected_index):
    psi = basis_state(control_bits)
    out = apply_cnot(psi, 0, 1)
    assert np.isclose(abs(flatten(out)[expected_index]), 1.0)


def test_cnot_with_control_after_target():
    # control = 1, target = 0: |01> -> |11>
    psi = basis_state([0, 1])
    out = apply_cnot(psi, 1, 0)
    assert np.isclose(abs(flatten(out)[3]), 1.0)


def test_cnot_rejects_same_qubit():
    with pytest.raises(ValueError):
        apply_cnot(zero_state(2), 0, 0)
