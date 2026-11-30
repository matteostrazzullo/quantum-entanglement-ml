"""Finite-shot kernel estimation experiment (small subset, Aer simulation).

For each seed: a stratified subset of `n_train` training samples (default 30) and the
full outer test set. For each feature map (no entanglement / ZZ):

* exact reference: QSVC + FidelityStatevectorKernel (same scaler, same C);
* shot-based:      QSVC + ShotKernel with 256 / 1024 / 4096 shots.

C and the scaler come from the exact-kernel model, so the only difference between the
exact and shot-based models is the sampling noise of the kernel entries. Only sampling
noise is simulated (no gate/readout noise).
"""
from __future__ import annotations

import numpy as np
from qiskit_machine_learning.algorithms import QSVC
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

from .data import make_split
from .experiment import SEEDS, mean_std
from .models import NOENT, ZZ, fit_model
from .shot_kernel import ShotKernel

SHOTS = (256, 1024, 4096)
N_TRAIN = 30
CONFIGS = (NOENT, ZZ)


def _offdiag(K):
    return K[~np.eye(K.shape[0], dtype=bool)]


def run_shot_experiment(seeds=SEEDS, shots_list=SHOTS, n_train: int = N_TRAIN):
    rows, example = [], {}
    for seed in seeds:
        sp = make_split(seed)
        idx, _ = train_test_split(np.arange(len(sp.y_train)), train_size=n_train,
                                  stratify=sp.y_train, random_state=seed)
        Xsub, ysub = sp.X_train[idx],sp.y_train[idx]
        for cfg in CONFIGS:
            exact = fit_model(cfg, Xsub, ysub, seed, (1.0,))
            Xtr, Xte = exact.transform(Xsub), exact.transform(sp.X_test)
            K_tr = exact.kernel.evaluate(Xtr)
            K_te = exact.kernel.evaluate(Xte, Xtr)
            acc_exact = exact.score(sp.X_test, sp.y_test)
            pred_exact = exact.predict(sp.X_test)
            for shots in shots_list:
                sk = ShotKernel(cfg.feature_map(), shots,
                                seed=seed *7919 + shots + 13 * int(cfg.entangling), psd="clip")
                clf = QSVC(quantum_kernel=sk, C=exact.C).fit(Xtr, ysub)
                pred = clf.predict(Xte)
                Kh_tr, Kh_te = sk.raw_matrix(Xtr, Xtr), sk.raw_matrix(Xte, Xtr)  # cached measurements
                raw = SVC(kernel="precomputed", C=exact.C).fit(Kh_tr, ysub)
                p_tr, p_te = _offdiag(K_tr), K_te.ravel()
                err = np.concatenate([_offdiag(Kh_tr) - p_tr, (Kh_te - K_te).ravel()])
                p_all = np.concatenate([p_tr, p_te])
                rows.append({
                    "seed": seed, "model": cfg.name, "shots": shots, "C": exact.C,
                    "n_pairs_measured": sk.n_circuits_run,
                    "kernel_rmse": float(np.sqrt(np.mean(err ** 2))),
                    "kernel_max_abs_err": float(np.abs(err).max()),
                    "kernel_bias": float(err.mean()),
                    "expected_rmse": float(np.sqrt(np.mean(p_all *(1 - p_all)) / shots)),  # binomial variance k(1-k)/shots
                    "min_eig_raw": sk.last_info["min_eigenvalue"],
                    "n_negative_eig": sk.last_info["n_negative"],
                    "acc_exact": acc_exact,
                    "acc_shots_clip": float(clf.score(Xte, sp.y_test)),
                    "acc_shots_raw_unclipped": float(raw.score(Kh_te,sp.y_test)),
                    "pred_agreement_with_exact": float(np.mean(pred== pred_exact)),
                })
                if seed == seeds[0] and shots == 1024:
                    example[cfg.name]={"exact": K_te.ravel().copy(),"estimate": Kh_te.ravel().copy()}
    return rows, example


def aggregate_shots(rows: list[dict]) -> dict:
    fields = ["kernel_rmse", "expected_rmse", "kernel_max_abs_err", "kernel_bias", "min_eig_raw",
              "n_negative_eig", "acc_exact", "acc_shots_clip", "acc_shots_raw_unclipped",
              "pred_agreement_with_exact"]
    out={}
    for model in sorted({r["model"] for r in rows}):
        out[model] = {}
        for shots in sorted({r["shots"] for r in rows}):
            sub = [r for r in rows if r["model"] == model and r["shots"] == shots]
            out[model][str(shots)] = {f: dict(zip(("mean", "std_ddof1"), mean_std([r[f] for r in sub])))
                                      for f in fields} | {"n_seeds": len(sub)}
    return out
