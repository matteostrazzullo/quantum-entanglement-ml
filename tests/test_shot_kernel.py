"""Shot-based kernel estimation and PSD handling."""
import numpy as np
import pytest
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator
from qiskit_machine_learning.algorithms import QSVC
from qiskit_machine_learning.kernels import FidelityStatevectorKernel

from quantum_entanglement_ml.data import make_split
from quantum_entanglement_ml.feature_maps import build_feature_map
from quantum_entanglement_ml.shot_kernel import ShotKernel, pair_circuit, psd_clip

X = np.random.default_rng(3).uniform(0, np.pi, size=(8, 2))
FMS = {"noent": build_feature_map(False), "zz": build_feature_map(True)}


@pytest.mark.parametrize("name", FMS)
def test_all_zero_probability_equals_fidelity_kernel(name):
    """Exact (infinite-shot) probability of the all-zero outcome of U(x) U(y)^dagger == kernel."""
    circ, xp, yp = pair_circuit(FMS[name])
    K = FidelityStatevectorKernel(feature_map=FMS[name]).evaluate(X)
    for i, j in [(0, 1), (2, 5), (3, 7)]:
        bound = circ.remove_final_measurements(inplace=False).assign_parameters(
            dict(zip(xp, X[i])) | dict(zip(yp, X[j])))
        p00 = Statevector(bound).probabilities()[0]
        assert p00 == pytest.approx(K[i, j], abs=1e-10)


def test_pair_circuit_structure():
    circ, xp, yp = pair_circuit(FMS["zz"])
    assert len(xp) == len(yp) == 2 and circ.count_ops()["measure"] == 2
    assert circ.count_ops()["cx"] == 8  # U(x) and U(y)^dagger, 4 CX each


@pytest.mark.parametrize("name", FMS)
def test_estimates_converge_to_exact_kernel_at_many_shots(name):
    sk = ShotKernel(FMS[name], shots=200_000, seed=1, psd="none")
    K_hat = sk.raw_matrix(X[:6], X[:6])
    K = FidelityStatevectorKernel(feature_map=FMS[name]).evaluate(X[:6])
    assert np.abs(K_hat - K).max() < 0.008  # ~6 sigma for p = 0.5


def test_estimator_is_binomial_unbiased():
    """Mean and variance of repeated 256-shot estimates match k and k(1-k)/shots."""
    x, y = X[0], X[1]
    k = FidelityStatevectorKernel(feature_map=FMS["zz"]).evaluate(x[None], y[None])[0, 0]
    est = np.array([ShotKernel(FMS["zz"], 256, seed=s, psd="none").raw_matrix(x[None], y[None])[0, 0]
                    for s in range(400)])
    se = np.sqrt(k * (1 - k) / 256)
    assert abs(est.mean() - k) < 4 * se / np.sqrt(400)
    assert 0.75 < est.var(ddof=1) / se**2 < 1.3


def test_shot_matrix_structure_and_determinism():
    sk = ShotKernel(FMS["zz"], 256, seed=5, psd="none")
    K = sk.raw_matrix(X, X)
    assert np.array_equal(K, K.T) and np.all(np.diag(K) == 1.0)
    assert sk.n_circuits_run == len(X) * (len(X) - 1) // 2  # unordered pairs only, no diagonal
    assert np.array_equal(K, ShotKernel(FMS["zz"], 256, seed=5, psd="none").raw_matrix(X, X))
    assert np.allclose(K * 256, np.round(K * 256))  # relative frequencies of integer counts
    n = sk.n_circuits_run
    sk.raw_matrix(X, X)
    assert sk.n_circuits_run == n  # cached: repeated requests return the same measurement


def test_finite_shot_matrix_is_not_psd_without_handling():
    sk = ShotKernel(FMS["noent"], 256, seed=2, psd="none")
    Xs = np.random.default_rng(0).uniform(0, np.pi, size=(30, 2))
    assert np.linalg.eigvalsh(sk.raw_matrix(Xs, Xs)).min() < -1e-3  # exact rank <= 16 of 30


# ------------------------------------------------------------------ PSD handling
def test_psd_clip_output_is_psd_symmetric_and_closest():
    rng = np.random.default_rng(1)
    A = rng.normal(size=(12, 12))
    K = (A + A.T) / 2
    Kp, P, info = psd_clip(K)
    assert np.allclose(Kp, Kp.T) and np.linalg.eigvalsh(Kp).min() > -1e-12
    assert info["n_negative"] == int((np.linalg.eigvalsh(K) < 0).sum()) > 0
    w, V = np.linalg.eigh(K)  # Frobenius-closest PSD matrix = clipped spectrum
    assert np.allclose(Kp, (V * np.maximum(w, 0)) @ V.T, atol=1e-10)
    assert np.allclose(P @ P, P, atol=1e-10)  # projector


def test_psd_clip_is_identity_on_exact_kernel_and_its_test_kernel():
    fm = FMS["zz"]
    ex = FidelityStatevectorKernel(feature_map=fm, enforce_psd=False)
    Xs = np.random.default_rng(0).uniform(0, np.pi, size=(30, 2))  # rank(K) <= 16 < 30
    Xt = np.random.default_rng(1).uniform(0, np.pi, size=(10, 2))
    K, Kt = ex.evaluate(Xs), ex.evaluate(Xt, Xs)
    Kp, P, info = psd_clip(K)
    assert info["n_kept"] <= 16
    assert np.allclose(Kp, K, atol=1e-9) and np.allclose(Kt @ P, Kt, atol=1e-9)


def test_shot_kernel_returns_psd_training_matrix_when_clipping():
    Xs = np.random.default_rng(0).uniform(0, np.pi, size=(30, 2))
    sk = ShotKernel(FMS["noent"], 256, seed=2, psd="clip")
    K = sk.evaluate(Xs)
    assert np.linalg.eigvalsh(K).min() > -1e-10
    assert sk.last_info["min_eigenvalue"] < 0 and sk.last_info["n_negative"] > 0
    assert sk.evaluate(Xs[:5], Xs).shape == (5, 30)
    with pytest.raises(ValueError):
        sk.evaluate(Xs[:5], Xs[:7])  # test-train kernel must be against the fitted training data


def test_qsvc_with_shot_kernel_matches_exact_qsvc_at_many_shots():
    sp = make_split(7)
    Xtr, ytr, Xte = sp.X_train[:20], sp.y_train[:20], sp.X_test[:10]
    lo, hi = Xtr.min(0), Xtr.max(0)
    Xtr, Xte = [(a - lo) / (hi - lo) * np.pi for a in (Xtr, Xte)]
    exact = QSVC(quantum_kernel=FidelityStatevectorKernel(feature_map=FMS["zz"]), C=10.0).fit(Xtr, ytr)
    shot = QSVC(quantum_kernel=ShotKernel(FMS["zz"], 100_000, seed=0), C=10.0).fit(Xtr, ytr)
    assert np.mean(exact.predict(Xte) == shot.predict(Xte)) >= 0.9


def test_aer_backend_is_noiseless_sampler():
    assert AerSimulator().options.noise_model is None
