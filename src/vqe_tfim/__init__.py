"""vqe_tfim: a small state-vector simulator and VQE study of the TFIM chain."""

__version__ = "0.1.0"

from .gates import rx, ry, rz, apply_1q, apply_cnot, H_GATE
from .state import zero_state, basis_state, flatten, to_tensor, norm_check
from .hamiltonian import tfim, exact_ground_state, analytic_two_site_energy
from .ansatz import n_params, ansatz_state, energy
from .gradients import partial_derivative, parameter_shift_grad
from .vqe import run_vqe, VQEResult
from .entanglement import schmidt_values, entanglement_entropy

__all__ = [
    "rx", "ry", "rz", "apply_1q", "apply_cnot", "H_GATE",
    "zero_state", "basis_state", "flatten", "to_tensor", "norm_check",
    "tfim", "exact_ground_state", "analytic_two_site_energy",
    "n_params", "ansatz_state", "energy",
    "partial_derivative", "parameter_shift_grad",
    "run_vqe", "VQEResult",
    "schmidt_values", "entanglement_entropy",
    "__version__",
]
