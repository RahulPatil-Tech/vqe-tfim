# ⚛️ vqe-tfim

> A lightweight state-vector quantum simulator and **Variational Quantum Eigensolver (VQE)** study of the 1D open-chain Transverse-Field Ising Model (TFIM).

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?logo=scipy&logoColor=white)
![Pytest](https://img.shields.io/badge/Tested%20with-Pytest-0A9EDC?logo=pytest&logoColor=white)

---

## 📌 Overview

`vqe-tfim` explores the ground-state energy of the open-chain **Transverse-Field Ising Model**:
```
H = -J \sum_{i} Z_i Z_{i+1} - h \sum_{i} X_i
```

* Built entirely from scratch using **NumPy** and **SciPy**.
* **Qiskit** is used *only* as an optional independent oracle during testing.

---

## 🚀 Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```
## 🧪 Run Tests

```bash
pytest -q
```

## 📊 Experiments

Run any of the included scripts below. All outputs are saved automatically to `results/`.

| Study | Command |
| :--- | :--- |
| **Circuit Depth** | `python experiments/depth_study.py --n 4 --depths 1 2 3 4 --starts 10` |
| **Optimizer Comparison** | `python experiments/optimizer_compare.py --n 4 --L 2 --starts 10` |
| **Barren Plateaus** | `python experiments/barren_plateau.py --n-values 4 6 8 --samples 300` |
| **Phase Sweep** | `python experiments/phase_sweep.py --n 6 --L 2 --steps 37` |

## 📚 Documentation

Full technical details and derivations are available in:
- [`docs/`](docs/)
- [`VQE_TFIM_Documentation.md`](VQE_TFIM_Documentation.md)
