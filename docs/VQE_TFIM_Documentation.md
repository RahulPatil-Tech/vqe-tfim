# VQE on the Transverse-Field Ising Model

Technical documentation for a small quantum circuit simulator and a Variational Quantum Eigensolver (VQE) study of the transverse-field Ising chain. The whole stack is written in Python and uses NumPy for state vectors and gates, SciPy for sparse Hamiltonians, exact diagonalization, and classical optimization.

If you are new to the project, read the Overview and Quick Start first, then skip to the module that interests you.

---

## Table of Contents

1. Overview
2. Repository Layout
3. Installation
4. Quick Start
5. Conventions
6. Module Reference
7. Running the Experiments
8. Testing
9. Known Limitations
10. Troubleshooting
11. Contributing
12. References

---

## 1. Overview

The project answers one question: how well does a simple hardware-efficient variational circuit approximate the ground state of a small spin chain, and what controls that accuracy?

The physical model is the open-chain transverse-field Ising model (TFIM):

    H = -J * sum_i Z_i Z_{i+1}  -  h * sum_i X_i

We fix J = 1 throughout unless a sweep says otherwise. The ground-state energy from exact diagonalization is the reference against which every VQE result is compared.

The code is deliberately low-level. We do not depend on Qiskit or PennyLane for the simulator itself. Those libraries are used only as independent oracles in the test suite, so that a bug in our gate convention does not silently pass our own tests.

### What the code can do

- Simulate pure-state circuits on up to about 16 qubits.
- Build the TFIM Hamiltonian as a sparse matrix.
- Compute the exact ground state for reference.
- Run VQE with a layered RY/RZ plus CNOT-ladder ansatz.
- Compute gradients by the parameter-shift rule.
- Run several SciPy optimizers and log their behavior.
- Measure barren-plateau gradient variance.
- Compute entanglement entropy across a bipartition.

### What it cannot do

- It does not run on quantum hardware.
- It does not model noise. Density-matrix support is an optional extension and is not part of the main package.

---

## 2. Repository Layout

    vqe-tfim/
    ├── README.md
    ├── requirements.txt
    ├── pyproject.toml
    ├── src/
    │   └── vqe_tfim/
    │       ├── __init__.py
    │       ├── gates.py          single-qubit and two-qubit gate functions
    │       ├── state.py          state initialization and helpers
    │       ├── hamiltonian.py    TFIM construction and exact diagonalization
    │       ├── ansatz.py         parameterized circuit and energy function
    │       ├── gradients.py      parameter-shift gradient
    │       ├── vqe.py            optimizer wrapper and run logging
    │       └── entanglement.py   Schmidt spectrum and entropy
    ├── experiments/
    │   ├── depth_study.py
    │   ├── optimizer_compare.py
    │   ├── barren_plateau.py
    │   └── phase_sweep.py
    ├── tests/
    │   ├── test_gates.py
    │   ├── test_hamiltonian.py
    │   ├── test_ansatz.py
    │   └── test_oracle.py        cross-checks against Qiskit (optional)
    ├── notebooks/
    │   └── analysis.ipynb
    ├── results/                  generated CSV and figure output (git-ignored)
    └── docs/
        └── this file

The split between `src/` and `experiments/` is intentional. Anything in `src/` should be importable and tested. Anything in `experiments/` is a script that imports from `src/` and writes to `results/`.

---

## 3. Installation

The project targets Python 3.10 or newer.

    python -m venv .venv
    source .venv/bin/activate        # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    pip install -e .

The required packages are:

- numpy (>= 1.24)
- scipy (>= 1.11)
- matplotlib (for experiment plots)
- pytest (for the test suite)

The optional oracle test needs `qiskit` and is skipped automatically if it is not installed.

To confirm the install worked:

    python -c "import vqe_tfim; print(vqe_tfim.__version__)"

---

## 4. Quick Start

The following reproduces a single VQE run on a 4-site chain at h/J = 1.

```python
import numpy as np
from vqe_tfim.hamiltonian import tfim, exact_ground_state
from vqe_tfim.ansatz import energy
from vqe_tfim.vqe import run_vqe

n, L = 4, 2
H = tfim(n, J=1.0, h=1.0)
E_exact, psi_exact = exact_ground_state(H)

result = run_vqe(H, n=n, L=L, method="BFGS", n_starts=5, seed=0)

print("exact energy:", E_exact)
print("VQE energy:  ", result.energy)
print("rel. error:  ", abs(result.energy - E_exact) / abs(E_exact))
print("evaluations: ", result.nfev)
```

Expected output for this configuration is a relative error on the order of 1e-3 or better. If you see something far larger, read the Troubleshooting section before going further.

---

## 5. Conventions

Most of the bugs in this kind of project come from disagreeing about conventions, so these are fixed for the whole codebase.

### Qubit ordering

Qubit 0 is the most significant axis. A state on n qubits is stored internally as a tensor of shape `(2,) * n`, where axis `q` corresponds to qubit `q`. When flattened with C order, the basis index is `x = b_0 * 2^(n-1) + b_1 * 2^(n-2) + ... + b_{n-1}`.

For example, on 2 qubits the state `|10>` (qubit 0 is 1, qubit 1 is 0) lives at flat index 2.

### Pauli matrices and rotations

    X = [[0, 1], [1, 0]]
    Y = [[0, -i], [i, 0]]
    Z = [[1, 0], [0, -1]]

Rotations follow the standard convention:

    RX(θ) = exp(-i θ X / 2)
    RY(θ) = exp(-i θ Y / 2)
    RZ(θ) = exp(-i θ Z / 2)

### Energy units

All energies are total energies, not per site. Relative error is computed as `|E_vqe - E_exact| / |E_exact|`.

### Complex numbers

State vectors are `complex128`. Energies returned to the user are real floats. The imaginary part of ⟨ψ|H|ψ⟩ is discarded only after checking that it is below 1e-10.

---

## 6. Module Reference

### 6.1 `vqe_tfim.gates`

Single-qubit rotations and the CNOT gate, along with the state-tensor operations that apply them.

#### `rx(theta)`, `ry(theta)`, `rz(theta)`

Return the 2×2 unitary for the named rotation.

#### `apply_1q(psi, U, q)`

Applies the 2×2 matrix `U` to qubit `q` of the state tensor `psi`. Cost is O(2^n). The function does not modify its input.

#### `apply_cnot(psi, c, t)`

Applies a CNOT with control `c` and target `t`. The function operates by slicing out the control = 1 subspace and flipping the target axis. Because removing the control axis shifts later axes down by one, the target axis index is adjusted when `t > c`. Do not remove this adjustment; the tests will catch it, but it is the first thing to check if CNOTs appear to act on the wrong qubit.

### 6.2 `vqe_tfim.state`

#### `zero_state(n)`

Returns `|0...0>` as a `(2,)*n` complex tensor.

#### `flatten(psi)`

Reshapes a state tensor to a flat vector of length 2^n. Use this before any operation involving the Hamiltonian matrix.

#### `norm_check(psi, tol=1e-10)`

Raises `ValueError` if the state is not normalized to within `tol`. Called automatically inside `ansatz_state` in debug mode.

### 6.3 `vqe_tfim.hamiltonian`

#### `tfim(n, J=1.0, h=1.0)`

Returns the TFIM Hamiltonian on an open chain of `n` sites as a `scipy.sparse.csr_matrix` of shape `(2^n, 2^n)`.

The construction builds each term as a Kronecker product of single-site operators padded with identities. For the system sizes in this project (n ≤ 16) the cost is dominated by the sparse matrix additions, not the Kronecker products, so this approach is adequate. If you need n > 16 for some reason, precompute the single-site operators once and reuse them.

The result is Hermitian to machine precision. `tfim` checks this with `abs(H - H.getH()).max() < 1e-12` before returning.

#### `exact_ground_state(H, k=1)`

Returns `(E0, psi0)` using `scipy.sparse.linalg.eigsh` with `which="SA"`. The returned state is normalized and has a fixed global phase determined by the solver. Compare states only through |⟨a|b⟩|², never through raw amplitudes.

#### `analytic_n2(J, h)`

Closed-form ground-state energy of the two-site chain, used in tests:

    E0 = -sqrt(4 J^2 + 4 h^2) ... (with the two-site open-chain convention in the test file)

The test file documents the exact expression used. Use it only for n = 2.

### 6.4 `vqe_tfim.ansatz`

#### `ansatz_state(theta, n, L)`

Builds the hardware-efficient state. Each of the L layers applies RY and RZ to every qubit, then a CNOT ladder from qubit 0 to n-1. The parameter vector has length 2nL, ordered layer by layer, then qubit by qubit, with RY before RZ.

If `theta` has the wrong length, the function raises `ValueError` with the expected length in the message.

#### `energy(theta, H, n, L)`

Returns the real part of ⟨ψ(θ)|H|ψ(θ)⟩. A warning is logged if the imaginary part exceeds 1e-10, since that usually means H is not Hermitian.

Note that `energy` takes a flat state through `flatten`, then uses `np.vdot`. `np.vdot` conjugates its first argument, which gives the bra-ket inner product.

### 6.5 `vqe_tfim.gradients`

#### `parameter_shift_grad(theta, H, n, L)`

Returns the gradient of `energy` with respect to each parameter, using

    dE/dθ_k = [E(θ + π/2 e_k) - E(θ - π/2 e_k)] / 2

This is exact for RX, RY, and RZ gates. It costs 2 × len(theta) energy evaluations per gradient call.

The function does not use finite differences. There is no step size to tune.

### 6.6 `vqe_tfim.vqe`

#### `run_vqe(H, n, L, method="BFGS", n_starts=5, seed=None, maxiter=500)`

Runs the optimizer from `n_starts` random initializations and returns the best result as a `VQEResult` dataclass with these fields:

- `energy`: best energy found
- `theta`: parameters at the best energy
- `nfev`: total energy evaluations across all starts
- `njev`: total gradient evaluations (zero for gradient-free methods)
- `converged`: whether the best run reported success
- `all_energies`: energies from every start, for diagnosing the landscape

Supported methods are `"BFGS"`, `"L-BFGS-B"`, `"COBYLA"`, and `"Nelder-Mead"`. Gradient-based methods use `parameter_shift_grad`. The gradient-free methods ignore it.

Initial parameters are drawn uniformly from [0, 2π). To use a different initialization, pass `init="small"`, which draws from [-0.1, 0.1].

#### `VQEResult`

The dataclass described above. It has a `to_dict()` method that is used by the experiment scripts when writing CSV files.

### 6.7 `vqe_tfim.entanglement`

#### `schmidt_values(psi, n, cut)`

Returns the singular values of the state reshaped across the bipartition after qubit `cut`. Useful for any cut position, not only the middle bond.

#### `entanglement_entropy(psi, n, cut=None)`

Von Neumann entropy of the reduced state on the first `cut` qubits. Defaults to the middle bond, `cut = n // 2`. Values below 1e-14 are dropped before taking logs to avoid log(0).

The entropy is in nats. Divide by ln(2) if you want bits.

---

## 7. Running the Experiments

Each experiment is a standalone script. They all write to `results/` and print a short summary.

    python experiments/depth_study.py --n 4 --depths 1 2 3 4 --starts 10
    python experiments/optimizer_compare.py --n 4 --L 2 --starts 10
    python experiments/barren_plateau.py --n-values 4 6 8 10 --samples 500
    python experiments/phase_sweep.py --n 6 --L 2 --h-min 0.2 --h-max 2.0 --steps 37

### 7.1 Depth study

Measures the best relative error at each depth L. Use this to see where adding layers stops helping.

### 7.2 Optimizer comparison

Runs each optimizer on the same Hamiltonian and seeds, then records energy error, evaluation count, and success rate. Use the same seed list for every method so the comparison is fair.

### 7.3 Barren plateau test

For each qubit count n, samples random parameter vectors and computes the partial derivative with respect to the first parameter. Plots the variance of that derivative on a log scale against n. A roughly straight line with negative slope is the expected signature. The script prints the fitted slope.

Expect this experiment to be slow above n = 10 because each sample requires a full statevector pass per gate.

### 7.4 Phase sweep

Sweeps h/J and at each point computes the exact ground state, runs VQE, and records the error and fidelity. It also records the middle-bond entanglement entropy of the exact state. The output CSV has columns:

    h_over_J, E_exact, E_vqe, rel_error, fidelity, entropy

Plot `rel_error` and `entropy` against `h_over_J` on the same axes. Their peaks should be near each other.

---

## 8. Testing

Run the full suite from the repository root:

    pytest -q

The tests are grouped by module:

- `test_gates.py` checks unitarity of every rotation, the Bell-state result, and the RX(π) identity up to phase.
- `test_hamiltonian.py` checks Hermiticity, the n = 2 analytic energy, and that `tfim` returns the expected sparsity pattern.
- `test_ansatz.py` checks that all-zero parameters give |0...0> and energy -(n-1)J, that the gradient matches a finite-difference check on a small case, and that wrong-length inputs raise.
- `test_oracle.py` compares `ansatz_state` against Qiskit's `Statevector` for random parameters on n = 3. It is skipped if Qiskit is not installed.

If the oracle test fails and the others pass, the most likely cause is a qubit-ordering mismatch with Qiskit, which uses the opposite convention for multi-qubit basis labels. Check the bit-reversal before changing the simulator.

---

## 9. Known Limitations

These are things the code does not handle, and results should be interpreted with them in mind.

- **Qubit count.** Memory scales as 2^n complex numbers. Practical limit on a laptop is around 16 qubits. Time per energy evaluation grows with the number of gates times 2^n.
- **Finite-size smearing.** The phase transition is at h/J = 1 only in the infinite-chain limit. Peak positions shift for small n.
- **Shot noise is absent.** All expectation values are exact. Results describe the algorithm under ideal conditions, not what a device would return.
- **Optimizer sensitivity.** Local minima are common for deeper circuits. Always use several random starts and report the spread.
- **Barren plateaus.** Random initialization on deep circuits yields vanishing gradients. The code does not currently include a remedy beyond the `init="small"` option.
- **No noise model.** The noise extension is not part of the main package.

---

## 10. Troubleshooting

**The VQE energy is below the exact ground-state energy.**
This should not happen for a correctly built Hamiltonian. The most common cause is a Hamiltonian that does not match the one used for `exact_ground_state`, for example different values of J or h, or a different n. Print both and compare.

**The VQE energy never gets close to the exact value, even with many layers.**
Check qubit ordering between `tfim` and `ansatz_state` first. Then check that the CNOT ladder direction matches what you intended. If both are consistent, try more starts or `init="small"`.

**`energy` returns a complex value or warns about imaginary parts.**
The Hamiltonian is not Hermitian. Run `abs(H - H.getH()).max()`. A value above 1e-12 means a term was added with the wrong sign or the wrong transpose.

**Gradients look wrong when compared to finite differences.**
Parameter shift is exact only for gates with eigenvalues ±1/2. Confirm that every parameterized gate uses the `exp(-iθG/2)` form. Finite-difference checks should use a step of about 1e-5 and a central difference.

**Fidelity values are near zero even when energies match.**
Fidelity is computed as |⟨a|b⟩|². If you compare raw amplitudes or take the modulus without squaring, you will get the wrong number. Also confirm that both states are flattened to length 2^n.

**The barren plateau script runs out of memory.**
Reduce `--samples` or `--n-values`. The script stores one full state per sample only transiently, so memory should not grow with the sample count. If it does, look for a list accumulating states.

---

## 11. Contributing

Keep changes small and tested. Before opening a pull request:

1. Run `pytest -q` and confirm all tests pass.
2. Add a test for any new gate or Hamiltonian term.
3. If you change an output format, update Section 7 of this document.
4. Do not change the qubit-ordering convention without updating Section 5 and every test that depends on it.

Use descriptive commit messages. Keep experiment scripts reproducible: every script should accept a `--seed` argument and write the seed into its output file.

---

## 12. References

- Peruzzo, A. et al. (2014). A variational eigenvalue solver on a photonic quantum processor. *Nature Communications*, 5, 4213.
- McClean, J. R. et al. (2018). Barren plateaus in quantum neural network training landscapes. *Nature Communications*, 9, 4812.
- Sachdev, S. (2011). *Quantum Phase Transitions* (2nd ed.). Cambridge University Press.
- Nielsen, M. A., and Chuang, I. L. (2010). *Quantum Computation and Quantum Information*. Cambridge University Press.
- Mitarai, K. et al. (2018). Quantum circuit learning. *Physical Review A*, 98, 032309. (Origin of the parameter-shift rule for these gate types.)

---

*Last updated alongside the first working release. Questions and corrections are welcome in the project issue tracker.*
