"""Cross-check the simulator against Qiskit.

Qiskit labels qubits in little-endian order: qubit 0 is the least significant
bit of the flat index. This project uses big-endian order, where qubit 0 is
the most significant bit. To compare, reverse the qubit axes of Qiskit's
tensor before flattening.

The test is skipped if Qiskit is not installed.
"""

import numpy as np
import pytest

qiskit = pytest.importorskip("qiskit")
from qiskit import QuantumCircuit  # noqa: E402
from qiskit.quantum_info import Statevector  # noqa: E402

from vqe_tfim.ansatz import ansatz_state, n_params  # noqa: E402


def qiskit_ansatz(theta, n, L):
    qc = QuantumCircuit(n)
    k = 0
    for _ in range(L):
        for q in range(n):
            qc.ry(theta[k], q); k += 1
            qc.rz(theta[k], q); k += 1
        for q in range(n - 1):
            qc.cx(q, q + 1)
    return Statevector(qc).data


def to_big_endian(flat, n):
    """Convert a little-endian Qiskit vector to our qubit-0-most-significant order."""
    tensor = flat.reshape((2,) * n)
    return np.transpose(tensor, axes=list(range(n))[::-1]).reshape(-1)


@pytest.mark.parametrize("n, L", [(2, 1), (3, 1), (3, 2), (4, 2)])
def test_ansatz_matches_qiskit(n, L):
    rng = np.random.default_rng(11)
    theta = rng.uniform(0, 2 * np.pi, n_params(n, L))

    ours = ansatz_state(theta, n, L)
    theirs = to_big_endian(qiskit_ansatz(theta, n, L), n)

    fidelity = abs(np.vdot(theirs, ours)) ** 2
    assert fidelity == pytest.approx(1.0, abs=1e-10)
