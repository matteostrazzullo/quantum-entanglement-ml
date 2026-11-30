"""Fold-local preprocessing, absence of train/test contamination, reproducibility."""
import dataclasses

import numpy as np
import pytest
from qiskit_machine_learning.kernels import FidelityStatevectorKernel
from sklearn.metrics.pairwise import rbf_kernel

from quantum_entanglement_ml import data, models
from quantum_entanglement_ml.data import make_split
from quantum_entanglement_ml.experiment import (mean_std, run_benchmark, run_lambda_sweep, run_seed,
                                                summarize_benchmark)
from quantum_entanglement_ml.models import MODELS, NOENT, RBF, ZZ, build_kernels, fit_model, \
    inner_folds, select_hyperparameters

SPLIT = make_split(7)


def rows(a):
    return {tuple(np.round(r, 12)) for r in a}


def test_split_is_deterministic_stratified_and_disjoint():
    s = make_split(7)
    assert np.array_equal(s.X_test, SPLIT.X_test) and np.array_equal(s.y_train, SPLIT.y_train)
    assert len(s.y_train) == 70 and len(s.y_test) == 30
    assert rows(s.X_train).isdisjoint(rows(s.X_test))
    assert np.bincount(s.y_test).tolist() == [15, 15] and np.bincount(s.y_train).tolist() == [35, 35]
    assert rows(s.X_train) | rows(s.X_test) == rows(s.X_all)


def test_make_split_returns_unscaled_features():
    # scaling happens inside the model pipeline, never before the split / CV
    X, _ = data.make_moons(n_samples=100, noise=data.NOISE, random_state=7)
    assert np.array_equal(SPLIT.X_all, X)


@pytest.mark.parametrize("cfg", MODELS, ids=lambda c: c.name)
def test_scalers_are_fitted_only_on_the_inner_training_fold(cfg, monkeypatch):
    fits = []
    original = data.make_scaler

    def spy(scale_max):
        sc = original(scale_max)
        fit = sc.fit

        def recording_fit(X, *a, **k):
            fits.append(np.array(X))
            return fit(X, *a, **k)

        sc.fit = recording_fit
        return sc

    monkeypatch.setattr(data, "make_scaler", spy)
    select_hyperparameters(cfg, SPLIT.X_train, SPLIT.y_train, 7, bw_grid=(1.0,), c_grid=(1.0,))
    folds = inner_folds(SPLIT.y_train, 7)
    assert len(fits) == len(folds) == models.CV_FOLDS
    for fitted_on, (tr, va) in zip(fits, folds):
        assert np.array_equal(fitted_on, SPLIT.X_train[tr])
        assert rows(fitted_on).isdisjoint(rows(SPLIT.X_train[va]))   # validation fold excluded
        assert rows(fitted_on).isdisjoint(rows(SPLIT.X_test))        # test set excluded
        assert len(fitted_on) < len(SPLIT.X_train)


def test_rbf_gamma_is_fold_local():
    tr, va = inner_folds(SPLIT.y_train, 7)[0]
    Xtr, Xva = SPLIT.X_train[tr], SPLIT.X_train[va]
    Ktr, Kva, info = build_kernels(RBF, 1.0, Xtr, Xva)
    A = data.make_scaler(np.pi).fit(Xtr).transform(Xtr)
    B = data.make_scaler(np.pi).fit(Xtr).transform(Xva)
    gamma = 1.0 / (2 * A.var())
    assert info["gamma"] == pytest.approx(gamma)
    assert np.allclose(Kva, rbf_kernel(B, A, gamma=gamma))
    assert not np.isclose(gamma, 1.0 / (2 * data.make_scaler(np.pi).fit_transform(SPLIT.X_train).var()))
    # the fit-side kernel and gamma do not depend on the validation data
    other = np.random.default_rng(0).normal(size=Xva.shape) * 10
    Ktr2, _, info2 = build_kernels(RBF, 1.0, Xtr, other)
    assert info2["gamma"] == info["gamma"] and np.array_equal(Ktr2, Ktr)


def test_selection_and_fit_do_not_depend_on_test_partition():
    rng = np.random.default_rng(1)
    altered = dataclasses.replace(SPLIT, X_test=rng.normal(size=SPLIT.X_test.shape) * 5,
                                  y_test=1 - SPLIT.y_test)
    a, b = run_seed(7, split=SPLIT), run_seed(7, split=altered)
    for n in a.models:
        ma, mb = a.models[n], b.models[n]
        assert (ma.bw, ma.C) == (mb.bw, mb.C)
        assert ma.selection.cv_table == mb.selection.cv_table
        assert np.array_equal(ma.scaler.data_min_, mb.scaler.data_min_)
        assert np.array_equal(ma.scaler.data_max_, mb.scaler.data_max_)
        assert ma.gamma == mb.gamma
        assert a.train_accuracy[n] == b.train_accuracy[n]


def test_all_classifiers_use_same_partition_folds_and_scaler_support(monkeypatch):
    calls = []
    original = models.inner_folds

    def spy(y, seed, folds=models.CV_FOLDS):
        out = original(y, seed, folds)
        calls.append((np.array(y), out))
        return out

    monkeypatch.setattr(models, "inner_folds", spy)
    r = run_seed(7, split=SPLIT)
    assert len(calls) == len(MODELS)
    for y, out in calls:
        assert np.array_equal(y, SPLIT.y_train)
        for (t1, v1), (t2, v2) in zip(out, calls[0][1]):
            assert np.array_equal(t1, t2) and np.array_equal(v1, v2)
    for m in r.models.values():
        assert m.n_train == len(SPLIT.y_train)
        assert np.array_equal(m.scaler.data_min_, SPLIT.X_train.min(0))  # fitted on the outer train set
        assert np.array_equal(m.scaler.data_max_, SPLIT.X_train.max(0))


def test_quantum_feature_map_receives_scaled_data(monkeypatch):
    seen = []
    original = FidelityStatevectorKernel.evaluate

    def spy(self, x_vec, y_vec=None):
        seen.append(np.array(x_vec))
        return original(self, x_vec, y_vec)

    monkeypatch.setattr(FidelityStatevectorKernel, "evaluate", spy)
    bw = 2.0
    m = fit_model(ZZ, SPLIT.X_train, SPLIT.y_train, 7, bw_grid=(bw,), c_grid=(1.0,))
    Xs = m.transform(SPLIT.X_train)
    assert Xs.min() == pytest.approx(0.0) and Xs.max() == pytest.approx(bw * np.pi)
    assert seen, "kernel was never evaluated"
    n_train = len(SPLIT.y_train)
    fit_sizes = {n_train} | {len(tr) for tr, _ in inner_folds(SPLIT.y_train, 7)}
    fitted = [a for a in seen if len(a) in fit_sizes]
    assert len(fitted) == 1 + models.CV_FOLDS  # final fit + one fit-side kernel per inner fold
    for arr in fitted:  # data used to FIT a kernel lie exactly in the scaler range
        assert arr.min() >= -1e-12 and arr.max() <= bw * np.pi + 1e-12
    # (validation/test points are transformed with the training scaler and may fall outside it)
    expected = (SPLIT.X_test - SPLIT.X_train.min(0)) / np.ptp(SPLIT.X_train, axis=0) * bw * np.pi
    assert np.allclose(m.transform(SPLIT.X_test), expected)  # test data use the train-fitted scaler


def test_run_seed_is_reproducible():
    a, b = run_seed(42), run_seed(42)
    assert a.accuracy == b.accuracy and a.train_accuracy == b.train_accuracy
    for n in a.models:
        assert a.models[n].selection.cv_table == b.models[n].selection.cv_table
    for n in a.entropy:
        assert np.array_equal(a.entropy[n], b.entropy[n])


def test_benchmark_and_sweep_are_reproducible():
    s1 = summarize_benchmark(run_benchmark((7, 42)))
    s2 = summarize_benchmark(run_benchmark((7, 42)))
    assert s1 == s2
    assert run_lambda_sweep((7,), (0.0, 1.0)) == run_lambda_sweep((7,), (0.0, 1.0))


def test_lambda_sweep_uses_identical_split_and_preprocessing(monkeypatch):
    seen = []
    original = data.make_scaler

    def spy(scale_max):
        seen.append(float(scale_max))
        return original(scale_max)

    monkeypatch.setattr(data, "make_scaler", spy)
    rows_ = run_lambda_sweep((7,), (0.0, 0.5, 1.0), bw=1.0)
    assert len(rows_) == 3 and {r["seed"] for r in rows_} == {7}
    assert set(seen) == {float(np.pi)}  # same data range for every lambda


def test_tuned_selection_uses_training_data_only():
    r = run_seed(7, tuned=True, split=SPLIT)
    for m in r.models.values():
        assert set(k[0] for k in m.selection.cv_table) > {m.bw}  # a real grid was searched
        assert m.selection.cv_table[(m.bw, m.C)] == max(m.selection.cv_table.values())


def test_mean_std_uses_sample_standard_deviation():
    assert mean_std([1.0, 2.0, 3.0]) == (2.0, 1.0)
