"""Entanglement analysis of feature-map states.

For a pure 2-qubit state |psi(x)>, the von Neumann entropy of the reduced
state of one qubit, S(rho_A) = -Tr[rho_A log2 rho_A], is a faithful entanglement
measure: 0 iff the state is a product state, 1 bit for a maximally entangled
(Bell) state. (For pure states S(rho_A) = S(rho_B).)
"""
from __future__ import annotations

import numpy as np
from qiskit.circuit import QuantumCircuit
from qiskit.quantum_info import Statevector, entropy, partial_trace


def feature_state(feature_map: QuantumCircuit, x: np.ndarray) -> Statevector:
    return Statevector(feature_map.assign_parameters(np.asarray(x, dtype=float)))


def entanglement_entropy(feature_map: QuantumCircuit, x: np.ndarray, keep: int = 0) -> float:
    """Entropy (bits) of qubit `keep`; the other qubit is traced out."""
    traced = [q for q in range(feature_map.num_qubits) if q != keep]  # trace out all other qubits
    rho = partial_trace(feature_state(feature_map, x), traced)  # reduced density matrix of the kept qubit
    return max(0.0,float(entropy(rho, base=2)))  # clip tiny negative round-off


def entropies(feature_map: QuantumCircuit, X: np.ndarray, keep: int = 0) -> np.ndarray:
    return np.array([entanglement_entropy(feature_map, x, keep) for x in X])


def summarize(S: np.ndarray, tol: float = 1e-6) -> dict:
    return {
        "mean": float(S.mean()),"std": float(S.std()), "min": float(S.min()),
        "max": float(S.max()), "median": float(np.median(S)),
        "frac_separable": float(np.mean(S <tol)),  # samples that are NOT entangled
        "tol": tol,
    }
