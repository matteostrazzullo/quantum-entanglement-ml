"""Experiment drivers.

Three clearly separated parts:

1. Main benchmark   - fixed bandwidth (data range [0, pi]; RBF gamma='scale');
                      only C is chosen, by inner CV on the training set.
2. Tuned benchmark  - hyper-parameter selection: bandwidth (and C) chosen by inner
                      CV on the training set only; test data never used.
3. Exploratory      - lambda sweep (ZZ interaction strength) and data-scale sweep.
                      Fixed settings per row, no selection on test accuracy; results are
                      descriptive.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .data import Split, make_split
from .entanglement import entropies
from .kernel_stats import kernel_properties
from .models import MODELS, NOENT, RBF, ZZ, ModelConfig, fit_model

SEEDS = (7, 42, 123, 0, 1, 2, 3, 4, 5, 6)
QUANTUM_BW_GRID = (0.25, 0.5, 1.0, 2.0)       # data range [0, bw*pi]
RBF_BW_GRID = (0.25, 0.5, 1.0, 2.0, 4.0)      # gamma multiplier
LAMBDAS = (0.0, 0.25, 0.5, 1.0, 2.0)
SCALES = (0.25, 0.5, 1.0, 2.0)
NAMES = tuple(m.name for m in MODELS)


@dataclass
class SeedResult:
    seed: int
    split: Split
    models: dict
    accuracy: dict
    train_accuracy: dict
    entropy: dict = field(default_factory=dict)  # quantum model name -> entropy of all samples


def _grid(cfg: ModelConfig, tuned: bool):
    if not tuned:
        return (1.0,)
    return RBF_BW_GRID if cfg.kind == "rbf" else QUANTUM_BW_GRID


def _entropy_all(model, split: Split) -> np.ndarray:
    # Samples are scaled with the scaler fitted on the training partition.
    return entropies(model.cfg.feature_map(), model.transform(split.X_all))


def run_seed(seed: int, tuned: bool = False, split: Split | None = None) -> SeedResult:
    split = split if split is not None else make_split(seed)
    models, ent = {}, {}
    for cfg in MODELS:
        models[cfg.name] = fit_model(cfg, split.X_train, split.y_train, seed, _grid(cfg, tuned))
        if cfg.kind == "quantum":
            ent[cfg.name] = _entropy_all(models[cfg.name], split)
    acc = {n: m.score(split.X_test, split.y_test) for n, m in models.items()}
    tr = {n: m.score(split.X_train, split.y_train) for n, m in models.items()}
    return SeedResult(seed, split, models, acc, tr, ent)


def run_benchmark(seeds=SEEDS, tuned: bool = False) -> list[SeedResult]:
    return [run_seed(s, tuned) for s in seeds]


def mean_std(values) -> tuple[float, float]:
    v = np.asarray(values, dtype=float)
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0  # sample std


def summarize_benchmark(results: list[SeedResult]) -> dict:
    out = {"seeds": [r.seed for r in results], "n_test": int(len(results[0].split.y_test)),
           "per_seed": {}, "mean": {}, "std_ddof1": {}}
    for r in results:
        out["per_seed"][str(r.seed)] = {
            "test_accuracy": r.accuracy, "train_accuracy": r.train_accuracy,
            "selected": {n: {"bw": m.bw, "C": m.C} for n, m in r.models.items()},
            "entropy_mean": {n: float(e.mean()) for n, e in r.entropy.items()},
            "entropy_frac_separable": {n: float(np.mean(e < 1e-6)) for n, e in r.entropy.items()},
        }
    for n in NAMES:
        out["mean"][n], out["std_ddof1"][n] = mean_std([r.accuracy[n] for r in results])
    d = np.array([r.accuracy[ZZ.name] - r.accuracy[NOENT.name] for r in results])  # paired: same data per seed
    out["paired_zz_minus_noent"] = {
        "mean": float(d.mean()), "std_ddof1": float(d.std(ddof=1)),
        "seeds_zz_better": int((d > 0).sum()), "ties": int((d == 0).sum()),
        "seeds_zz_worse": int((d < 0).sum()),
    }
    return out


def run_lambda_sweep(seeds=SEEDS, lambdas=LAMBDAS, bw: float = 1.0) -> list[dict]:
    """ZZ strength sweep. Same split and same preprocessing (data range [0, bw*pi]) for
    every lambda; C by inner CV. Changing lambda changes the whole kernel, not only the
    amount of entanglement."""
    rows = []
    for seed in seeds:
        split = make_split(seed)
        for lam in lambdas:
            cfg = ModelConfig(f"ZZ lam={lam:g}", "quantum", entangling=True, zz_strength=lam)
            m = fit_model(cfg, split.X_train, split.y_train, seed, (bw,))
            S = _entropy_all(m, split)
            K = m.kernel.evaluate(m.transform(split.X_train))
            rows.append({"seed": seed, "lam": lam, "C": m.C,
                         "test_accuracy": m.score(split.X_test, split.y_test),
                         "train_accuracy": m.score(split.X_train, split.y_train),
                         "mean_entropy": float(S.mean()),
                         **kernel_properties(K, split.y_train)})
    return rows


def run_scale_sweep(seeds=SEEDS, scales=SCALES) -> list[dict]:
    """Exploratory data-scale sweep (data range [0, s*pi], lambda = 1). The RBF model is
    included for reference: with min-max scaling and gamma='scale' its kernel does not
    depend on s, so it is fitted once per seed."""
    rows = []
    for seed in seeds:
        split = make_split(seed)
        rbf = fit_model(RBF, split.X_train, split.y_train, seed, (1.0,))
        acc_rbf = rbf.score(split.X_test, split.y_test)
        for s in scales:
            zz = fit_model(ZZ, split.X_train, split.y_train, seed, (s,))
            ne = fit_model(NOENT, split.X_train, split.y_train, seed, (s,))
            rows.append({"seed": seed, "scale": s,
                         "acc_zz": zz.score(split.X_test, split.y_test),
                         "acc_noent": ne.score(split.X_test, split.y_test),
                         "acc_rbf": acc_rbf,
                         "mean_entropy_zz": float(_entropy_all(zz, split).mean())})
    return rows


def aggregate(rows: list[dict], key: str, fields: list[str]) -> dict:
    """Per-group mean and sample std (ddof=1) over seeds."""
    out = {}
    for g in sorted({r[key] for r in rows}):
        sub = [r for r in rows if r[key] == g]
        out[str(g)] = {f: dict(zip(("mean", "std_ddof1"), mean_std([r[f] for r in sub]))) for f in fields}
        out[str(g)]["n_seeds"] = len(sub)
    return out
