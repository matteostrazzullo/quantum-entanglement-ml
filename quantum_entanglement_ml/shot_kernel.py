"""Shot-based estimation of the fidelity kernel (compute-uncompute circuit).

For a pair (x, y) the circuit is  U(x) followed by U(y)^dagger  on |00>, then all
qubits are measured. The probability of the all-zero outcome is

    P(00) = |<00| U(y)^dagger U(x) |00>|^2 = |<phi(y)|phi(x)>|^2 = k(x, y),

so k_hat(x, y) = (#all-zero outcomes) / shots is an unbiased estimator with
variance k (1 - k) / shots (binomial sampling). Simulation uses qiskit_aer.AerSimulator
without a noise model: it reproduces finite-sampling noise ONLY, not gate, readout or
decoherence errors of real hardware.

Conventions
* k_hat(x, x) = 1 is set without running a circuit (U U^dagger = identity).
* k_hat is symmetric: each unordered pair is measured once and cached, so repeated
  calls (e.g. fit then predict) return the same measured value.
* A finite-shot Gram matrix is generally not positive semidefinite. Handling
  ("clip"): eigenvalue clipping of the training matrix, K_psd = V_+ L_+ V_+^T, and the
  consistent projection of test-train kernels, K_test_psd = K_test V_+ V_+^T, which is
  the kernel of the training embedding clipped to its non-negative eigenspace.
  For a training matrix that is already PSD both maps are the identity (up to the
  eigenvalue tolerance). Qiskit's `enforce_psd=True` applies the same clipping to the
  training matrix only.
"""
from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit_aer import AerSimulator
from qiskit_machine_learning.kernels import BaseKernel

EIG_TOL = 1e-10


def psd_clip(K: np.ndarray, tol: float = EIG_TOL):
    """Clip the negative spectrum of a symmetric matrix.

    Returns (K_psd, P, info): K_psd = V_+ L_+ V_+^T, P = V_+ V_+^T (projector on the
    eigenspace with eigenvalue > tol * max eigenvalue) and spectrum diagnostics.
    """
    w, V = np.linalg.eigh((K + K.T) / 2)
    keep = w > tol * max(w.max(), 1e-300)  # drops negative and numerically zero eigenvalues
    Vp = V[:, keep]
    info = {"min_eigenvalue": float(w.min()), "n_negative": int((w < -tol).sum()),
            "n_kept": int(keep.sum())}
    return (Vp * w[keep]) @ Vp.T, Vp @ Vp.T, info


def pair_circuit(feature_map: QuantumCircuit):
    """Parametrised U(x) . U(y)^dagger . measure_all circuit and its (x, y) parameters."""
    n = feature_map.num_qubits
    ys = ParameterVector("y", n)
    fy = feature_map.assign_parameters(list(ys))
    qc = QuantumCircuit(n)
    qc.compose(feature_map, inplace=True)
    qc.compose(fy.inverse(), inplace=True)  # U(y)^dagger undoes the encoding of y
    qc.measure_all()
    return qc, list(feature_map.parameters), list(ys)


class ShotKernel(BaseKernel):
    """Kernel estimated from `shots` measurements per pair; usable by `QSVC`."""

    def __init__(self, feature_map: QuantumCircuit, shots: int, seed: int,
                 psd: str = "clip", backend: AerSimulator | None = None):
        super().__init__(feature_map=feature_map, enforce_psd=False)
        if psd not in ("clip", "none"):
            raise ValueError("psd must be 'clip' or 'none'")
        self.shots, self.seed, self.psd = int(shots), int(seed), psd
        self.backend = backend or AerSimulator()
        self._circ, self._xp, self._yp = pair_circuit(feature_map)
        self._cache: dict = {}
        self._train_X = None
        self._projector = None
        self.last_info: dict = {}
        self.n_circuits_run = 0

    # ------------------------------------------------------------ measurement
    @staticmethod
    def _key(x, y):
        a, b = np.asarray(x, float).tobytes(), np.asarray(y, float).tobytes()  # k(x, y) = k(y, x): order-free key
        return (a, b) if a <= b else (b, a)

    def raw_matrix(self, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        """Measured (unprocessed) kernel matrix K_hat[i, j] ~ k(X[i], Y[j])."""
        X, Y = np.asarray(X, float), np.asarray(Y, float)
        todo, keys = [], set()
        for x in X:
            for y in Y:
                k = self._key(x, y)
                if k not in self._cache and k not in keys and not np.array_equal(x, y):
                    keys.add(k)
                    todo.append((x, y, k))
        if todo:
            circuits = []
            for x, y, _ in todo:
                binding =dict(zip(self._xp, x)) | dict(zip(self._yp,y))
                circuits.append(self._circ.assign_parameters(binding))
            counts = self.backend.run(circuits, shots=self.shots,
                                      seed_simulator=self.seed).result().get_counts()
            counts = [counts] if isinstance(counts, dict) else counts
            zeros = "0" * self.feature_map.num_qubits
            for (_, _, k), c in zip(todo, counts):
                self._cache[k] = c.get(zeros, 0)/self.shots  # frequency of the all-zero outcome estimates k
            self.n_circuits_run += len(todo)
        K = np.empty((len(X), len(Y)))
        for i, x in enumerate(X):
            for j, y in enumerate(Y):
                K[i, j] = 1.0 if np.array_equal(x,y) else self._cache[self._key(x, y)]
        return K

    # ------------------------------------------------------------ BaseKernel API
    def evaluate(self, x_vec: np.ndarray, y_vec: np.ndarray | None = None) -> np.ndarray:
        x_vec, y_vec = self._validate_input(x_vec, y_vec)
        symmetric = y_vec is None or np.array_equal(x_vec, y_vec)
        if symmetric:  # training Gram matrix
            K = self.raw_matrix(x_vec, x_vec)
            if self.psd == "none":
                return K
            K_psd, self._projector, self.last_info = psd_clip(K)
            self._train_X =np.array(x_vec)
            return K_psd
        K = self.raw_matrix(x_vec, y_vec)
        if self.psd== "none":
            return K
        if self._train_X is None or not np.array_equal(y_vec, self._train_X):
            raise ValueError("test-train kernel requested before the training Gram matrix "
                             "(or for different training data)")
        return K @ self._projector  # same positive eigenspace as the training matrix
