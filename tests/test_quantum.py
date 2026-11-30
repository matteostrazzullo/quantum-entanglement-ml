"""Feature maps, fidelity kernels, entanglement entropy."""
import warnings

import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit
from qiskit.circuit.library import zz_feature_map
from qiskit.quantum_info import Statevector, entropy, partial_trace
from qiskit_machine_learning.kernels import FidelityStatevectorKernel

from quantum_entanglement_ml.entanglement import entanglement_entropy, entropies, feature_state, summarize
from quantum_entanglement_ml.feature_maps import build_feature_map
from quantum_entanglement_ml.kernel_stats import kernel_properties, kernel_target_alignment

X = np.random.default_rng(0).uniform(0, np.pi, size=(30, 2))
MAPS = {"noent": build_feature_map(False), "zz1": build_feature_map(True),
        "zz_half": build_feature_map(True, zz_strength=0.5), "zz2": build_feature_map(True, zz_strength=2.0)}


def schmidt_entropy(state: Statevector) -> float:
    """Independent reference: Shannon entropy of the squared Schmidt coefficients."""
    s = np.linalg.svd(state.data.reshape(2, 2), compute_uv=False) ** 2
    s = s[s > 1e-15]
    return float(-(s * np.log2(s)).sum())


# ---------------------------------------------------------------- circuits
def test_circuits_differ_only_by_the_zz_block():
    prod, zz = MAPS["noent"].count_ops(), MAPS["zz1"].count_ops()
    assert "cx" not in prod and zz["cx"] == 4
    assert zz["h"] == prod["h"]
    assert zz["p"] - prod["p"] == 2  # one ZZ phase gate per repetition


def test_zz_map_at_lambda_one_matches_qiskit_zz_feature_map():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = zz_feature_map(2, reps=2, entanglement="linear")
    for x in X[:10]:
        a, b = feature_state(MAPS["zz1"], x), Statevector(ref.assign_parameters(x))
        assert abs(np.vdot(a.data, b.data)) == pytest.approx(1.0, abs=1e-10)


# ---------------------------------------------------------------- kernel
@pytest.mark.parametrize("name", MAPS)
def test_fidelity_kernel_is_a_valid_kernel(name):
    K = FidelityStatevectorKernel(feature_map=MAPS[name]).evaluate(X)
    assert np.allclose(K, K.T, atol=1e-10)
    assert np.allclose(np.diag(K), 1.0, atol=1e-10)
    assert K.min() >= -1e-10 and K.max() <= 1 + 1e-10
    assert np.linalg.eigvalsh(K).min() > -1e-8  # positive semi-definite


def test_kernel_is_squared_state_overlap():
    x, y = X[0], X[1]
    a, b = feature_state(MAPS["zz1"], x), feature_state(MAPS["zz1"], y)
    k = FidelityStatevectorKernel(feature_map=MAPS["zz1"]).evaluate(x[None], y[None])[0, 0]
    assert k == pytest.approx(abs(np.vdot(a.data, b.data)) ** 2, abs=1e-10)


def test_non_entangling_kernel_factorises_over_features():
    """Product circuit => k(x,y) = k_1(x0,y0) * k_2(x1,y1), each a one-qubit fidelity."""
    def one_qubit_state(t):
        qc = QuantumCircuit(1)
        for _ in range(2):
            qc.h(0)
            qc.p(2.0 * t, 0)
        return Statevector(qc).data

    K = FidelityStatevectorKernel(feature_map=MAPS["noent"]).evaluate(X[:8])
    for i in range(8):
        for j in range(8):
            f = [abs(np.vdot(one_qubit_state(X[i, q]), one_qubit_state(X[j, q]))) ** 2 for q in (0, 1)]
            assert K[i, j] == pytest.approx(f[0] * f[1], abs=1e-10)


def test_zz_kernel_does_not_factorise_in_general():
    K = FidelityStatevectorKernel(feature_map=MAPS["zz1"]).evaluate(X[:8])
    # one-qubit marginal reference built from the product circuit with the same single-qubit layers
    P = FidelityStatevectorKernel(feature_map=MAPS["noent"]).evaluate(X[:8])
    assert not np.allclose(K, P, atol=1e-3)


# ---------------------------------------------------------------- lambda = 0 limit
def test_zero_zz_strength_reproduces_non_entangling_map():
    zero = build_feature_map(True, zz_strength=0.0)
    for x in X[:10]:
        a, b = feature_state(zero, x), feature_state(MAPS["noent"], x)
        assert np.allclose(a.data, b.data, atol=1e-12)
        assert entanglement_entropy(zero, x) < 1e-10
    Kz = FidelityStatevectorKernel(feature_map=zero).evaluate(X)
    Kn = FidelityStatevectorKernel(feature_map=MAPS["noent"]).evaluate(X)
    assert np.allclose(Kz, Kn, atol=1e-12)


def test_entropy_vanishes_continuously_as_lambda_goes_to_zero():
    x = np.array([0.8, 2.2])
    # (entropy is periodic in lambda, so monotonicity is only expected for small lambda)
    vals = [entanglement_entropy(build_feature_map(True, zz_strength=l), x) for l in (0.01, 0.001, 0.0001)]
    assert vals[0] > vals[1] > vals[2] >= 0.0
    assert vals[2] < 1e-3


# ---------------------------------------------------------------- entropy
def test_non_entangling_states_are_separable():
    assert entropies(MAPS["noent"], X).max() < 1e-10


def test_entangling_gate_does_not_always_entangle():
    assert entanglement_entropy(MAPS["zz1"], [np.pi, np.pi]) < 1e-10  # ZZ phase vanishes here
    S = entropies(MAPS["zz1"], X)
    assert S.max() > 0.05 and S.min() < S.max()


@pytest.mark.parametrize("name", ["zz1", "zz_half", "zz2"])
def test_entropy_matches_independent_schmidt_calculation(name):
    for x in X[:12]:
        assert entanglement_entropy(MAPS[name], x) == pytest.approx(
            schmidt_entropy(feature_state(MAPS[name], x)), abs=1e-9)


def test_entropy_is_symmetric_and_bounded():
    for x in X[:12]:
        s0, s1 = (entanglement_entropy(MAPS["zz1"], x, q) for q in (0, 1))
        assert 0.0 <= s0 <= 1.0 + 1e-12 and s0 == pytest.approx(s1, abs=1e-9)


def test_entropy_reference_states():
    bell = QuantumCircuit(2)
    bell.h(0)
    bell.cx(0, 1)
    assert entropy(partial_trace(Statevector(bell), [1]), base=2) == pytest.approx(1.0)
    theta = 0.4  # cos|00> + sin|11>  ->  binary entropy of cos^2
    p = np.cos(theta) ** 2
    qc = QuantumCircuit(2)
    qc.ry(2 * theta, 0)
    qc.cx(0, 1)
    expected = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
    assert entropy(partial_trace(Statevector(qc), [1]), base=2) == pytest.approx(expected)
    assert entropy(partial_trace(Statevector(QuantumCircuit(2)), [1]), base=2) == pytest.approx(0.0)


def test_summarize_counts_separable_fraction():
    s = summarize(np.array([0.0, 0.0, 0.5, 1.0]))
    assert s["frac_separable"] == 0.5 and s["max"] == 1.0 and s["mean"] == pytest.approx(0.375)


# ---------------------------------------------------------------- kernel statistics
def test_kernel_target_alignment_limits():
    y = np.array([0, 0, 1, 1, 1])
    ideal = np.outer(2 * y - 1, 2 * y - 1).astype(float)
    assert kernel_target_alignment(ideal, y) == pytest.approx(1.0)
    assert kernel_target_alignment(np.eye(5), y) < 0.5
    props = kernel_properties(np.eye(5), y)
    assert props["offdiag_mean"] == 0.0 and props["min_eigenvalue"] == pytest.approx(1.0)
