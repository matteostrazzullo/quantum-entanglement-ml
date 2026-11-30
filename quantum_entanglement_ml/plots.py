"""Figures (colour-blind-safe palette), saved as PNG in results/."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics.pairwise import rbf_kernel

from .experiment import NAMES, SeedResult
from .feature_maps import build_feature_map
from .models import NOENT, RBF, ZZ

CLASS_COLORS = ["#0072B2", "#E69F00"]
MODEL_COLORS = {RBF.name: "#009E73", NOENT.name: "#0072B2", ZZ.name: "#D55E00"}


def _save(fig, path: Path):
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_circuits(out: Path, reps: int = 2):
    for entangling, name in ((False, "circuit_no_entanglement.png"), (True, "circuit_zz_entanglement.png")):
        fig = build_feature_map(entangling, reps).draw("mpl", fold=-1)
        fig.suptitle(("ZZ-type entangling" if entangling else "Non-entangling")
                     + f" feature map, reps={reps} (x0, x1 = scaled data features)", y=1.02)
        _save(fig, out / name)


def plot_decision_boundaries(r: SeedResult, out: Path, grid_n: int = 50):
    s = r.split
    lo, hi = s.X_all.min(0), s.X_all.max(0)
    pad = 0.1 * (hi - lo)
    gx, gy = np.meshgrid(np.linspace(lo[0] - pad[0], hi[0] + pad[0], grid_n),
                         np.linspace(lo[1] - pad[1], hi[1] + pad[1], grid_n))
    G = np.c_[gx.ravel(), gy.ravel()]  # raw coordinates; each model applies its own fitted scaler
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharex=True, sharey=True)
    for ax, n in zip(axes, NAMES):
        Z = r.models[n].predict(G).reshape(gx.shape)
        ax.contourf(gx, gy, Z, levels=[-0.5, 0.5, 1.5], colors=CLASS_COLORS, alpha=0.25)
        ax.contour(gx, gy, Z, levels=[0.5], colors="k", linewidths=1.2)
        for c in (0, 1):
            ax.scatter(*s.X_train[s.y_train == c].T, c=CLASS_COLORS[c], edgecolor="k", s=36, marker="o")
            ax.scatter(*s.X_test[s.y_test == c].T, c=CLASS_COLORS[c], edgecolor="k", s=60, marker="X")
        ax.set_title(f"{n}\ntest acc = {r.accuracy[n]:.3f}")
        ax.set_xlabel("feature 1 (raw)")
    axes[0].set_ylabel("feature 2 (raw)")
    fig.suptitle(f"Decision boundaries, main benchmark, seed {r.seed} (o = train, X = test)", y=1.02)
    _save(fig, out / "decision_boundaries.png")


def plot_accuracy(summary_main: dict, summary_tuned: dict, out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    for ax, (title, summ) in zip(axes, (("Main benchmark (fixed bandwidth, C by CV)", summary_main),
                                        ("Tuned benchmark (bandwidth and C by CV)", summary_tuned))):
        seeds = summ["seeds"]
        for i, n in enumerate(NAMES):
            accs = np.array([summ["per_seed"][str(sd)]["test_accuracy"][n] for sd in seeds])
            ax.bar(i, accs.mean(), yerr=accs.std(ddof=1), capsize=6, color=MODEL_COLORS[n], alpha=0.75)
            ax.scatter(np.full(len(accs), i) + np.linspace(-0.15, 0.15, len(accs)), accs,
                       c="k", s=14, zorder=3)
        ax.set_xticks(range(3), [n.replace(" (", "\n(") for n in NAMES])
        ax.set_title(f"{title}\nmean ± sample std over {len(seeds)} seeds (dots = seeds)")
    axes[0].set_ylabel("test accuracy")
    axes[0].set_ylim(0.3, 1.02)
    _save(fig, out / "accuracy_comparison.png")


def plot_entropy_hist(results: list[SeedResult], out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, n in zip(axes, (NOENT.name, ZZ.name)):
        S = np.concatenate([r.entropy[n] for r in results])
        ax.hist(S, bins=np.linspace(0, 1, 26), color=MODEL_COLORS[n], edgecolor="k")
        ax.axvline(S.mean(), color="k", ls="--", label=f"mean = {S.mean():.3f} bit")
        ax.set_xlabel("von Neumann entropy of one qubit [bits]  (0 = product, 1 = Bell)")
        ax.set_ylabel("number of samples")
        ax.set_title(n)
        ax.legend()
    fig.suptitle(f"Entanglement entropy of feature-map states ({len(results)} seeds x "
                 f"{len(results[0].split.y_all)} samples, main benchmark)", y=1.03)
    _save(fig, out / "entanglement_entropy_hist.png")


def plot_kernels(r: SeedResult, out: Path):
    s = r.split
    order = np.argsort(s.y_all, kind="stable")
    Xraw = s.X_all[order]
    n0 = int((s.y_all == 0).sum())
    Ks = {}
    for n in NAMES:
        m = r.models[n]
        Xs = m.transform(Xraw)
        Ks[n] = rbf_kernel(Xs, gamma=m.gamma) if m.cfg.kind == "rbf" else m.kernel.evaluate(Xs)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for ax, n in zip(axes, NAMES):
        im = ax.imshow(Ks[n], vmin=0, vmax=1, cmap="viridis")
        ax.axhline(n0 - 0.5, color="w", lw=1)
        ax.axvline(n0 - 0.5, color="w", lw=1)
        ax.set_title(("RBF kernel" if n == RBF.name else "Fidelity kernel") + f"\n{n}")
        ax.set_xlabel("sample index (sorted by class)")
    fig.colorbar(im, ax=axes, shrink=0.8, label="k(x, x')")
    fig.suptitle(f"Kernel matrices, main benchmark, seed {r.seed}, all {len(Xraw)} samples "
                 "(white lines separate the classes)", y=1.03)
    _save(fig, out / "kernel_heatmaps.png")


def _errorbar(ax, x, rows, key, group, **kw):
    mu = [np.mean([r[key] for r in rows if r[group] == g]) for g in x]
    sd = [np.std([r[key] for r in rows if r[group] == g], ddof=1) for g in x]
    ax.errorbar(x, mu, yerr=sd, marker="o", capsize=4, **kw)


def plot_lambda_sweep(rows: list[dict], main_summary: dict, out: Path):
    lams = sorted({r["lam"] for r in rows})
    fig, axes = plt.subplots(1, 4, figsize=(20, 4))
    fig.subplots_adjust(wspace=0.35)
    _errorbar(axes[0], lams, rows, "test_accuracy", "lam", color=MODEL_COLORS[ZZ.name], label="QSVC, ZZ strength λ")
    axes[0].axhline(main_summary["mean"][RBF.name], color=MODEL_COLORS[RBF.name], ls="--", label="RBF-SVM (main, mean)")
    axes[0].set_ylabel("test accuracy")
    axes[0].legend(fontsize=8)
    _errorbar(axes[1], lams, rows, "mean_entropy", "lam", color="k")
    axes[1].set_ylabel("mean entropy [bits]")
    _errorbar(axes[2], lams, rows, "alignment", "lam", color="k")
    axes[2].set_ylabel("target alignment (train)")
    _errorbar(axes[3], lams, rows, "offdiag_mean", "lam", color="k")
    axes[3].set_ylabel("mean off-diag. kernel (train)")
    for ax in axes:
        ax.set_xlabel("ZZ interaction strength λ")
    fig.suptitle(f"λ sweep (exploratory; fixed data range [0, π]; mean ± sample std over "
                 f"{len({r['seed'] for r in rows})} seeds). λ = 0 is the non-entangling kernel.", y=1.04)
    _save(fig, out / "lambda_sweep.png")


def plot_scale_sweep(rows: list[dict], out: Path):
    scales = sorted({r["scale"] for r in rows})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    ax = axes[0]
    for key, lab, col in (("acc_zz", ZZ.name, MODEL_COLORS[ZZ.name]),
                          ("acc_noent", NOENT.name, MODEL_COLORS[NOENT.name]),
                          ("acc_rbf", RBF.name, MODEL_COLORS[RBF.name])):
        _errorbar(ax, scales, rows, key, "scale", label=lab, color=col)
    ax.set_xscale("log", base=2)
    ax.set_xticks(scales, [f"{s}" for s in scales])
    ax.set_xlabel("data range = [0, s·π]")
    ax.set_ylabel("test accuracy")
    ax.legend()
    ax.set_title("Accuracy vs data scale (exploratory)")
    ax = axes[1]
    for s in scales:
        sub = [r for r in rows if r["scale"] == s]
        ax.scatter([r["mean_entropy_zz"] for r in sub], [r["acc_zz"] for r in sub], s=30, label=f"s={s}")
    ax.set_xlabel("mean entanglement entropy of ZZ map [bits]")
    ax.set_ylabel("test accuracy (ZZ QSVC)")
    ax.legend()
    ax.set_title("Entropy vs accuracy (one dot = one seed)")
    _save(fig, out / "entanglement_vs_accuracy_sweep.png")


def plot_shot_kernel(rows: list[dict], example: dict, out: Path):
    shots = sorted({r["shots"] for r in rows})
    models = [NOENT.name, ZZ.name]
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.2))
    fig.subplots_adjust(wspace=0.35)

    def stat(m, key, s):
        v = [r[key] for r in rows if r["model"] == m and r["shots"] == s]
        return np.mean(v), np.std(v, ddof=1)

    ax = axes[0]
    for m in models:
        mu, sd = zip(*[stat(m, "kernel_rmse", s) for s in shots])
        ax.errorbar(shots, mu, yerr=sd, marker="o", capsize=4, color=MODEL_COLORS[m], label=m)
    th = [np.mean([r["expected_rmse"] for r in rows if r["shots"] == s]) for s in shots]
    ax.plot(shots, th, "k--", label="binomial prediction")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(shots, [str(s) for s in shots])
    ax.set_xlabel("shots per kernel entry")
    ax.set_ylabel("RMSE of k_hat vs exact kernel")
    ax.legend(fontsize=8)
    ax.set_title("Kernel estimation error")

    ax = axes[1]
    for m in models:
        mu, sd = zip(*[stat(m, "acc_shots_clip", s) for s in shots])
        ax.errorbar(shots, mu, yerr=sd, marker="o", capsize=4, color=MODEL_COLORS[m], label=f"{m}, shots")
        ax.axhline(np.mean([r["acc_exact"] for r in rows if r["model"] == m]), color=MODEL_COLORS[m],
                   ls=":", label=f"{m}, exact kernel")
    ax.set_xscale("log", base=2)
    ax.set_xticks(shots, [str(s) for s in shots])
    ax.set_xlabel("shots per kernel entry")
    ax.set_ylabel("test accuracy (30 train samples)")
    ax.legend(fontsize=7)
    ax.set_title("QSVC accuracy, PSD-clipped kernel")

    ax = axes[2]
    for m in models:
        mu, sd = zip(*[stat(m, "min_eig_raw", s) for s in shots])
        ax.errorbar(shots, mu, yerr=sd, marker="o", capsize=4, color=MODEL_COLORS[m], label=m)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xscale("log", base=2)
    ax.set_xticks(shots, [str(s) for s in shots])
    ax.set_xlabel("shots per kernel entry")
    ax.set_ylabel("smallest eigenvalue of raw K_hat (train)")
    ax.legend(fontsize=8)
    ax.set_title("Finite-shot Gram matrix is not PSD")

    ax = axes[3]
    for m in models:
        ax.scatter(example[m]["exact"], example[m]["estimate"], s=6, alpha=0.5, color=MODEL_COLORS[m], label=m)
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("exact kernel (test x train)")
    ax.set_ylabel("estimated kernel, 1024 shots")
    ax.legend(fontsize=8)
    ax.set_title("Exact vs estimated entries (one seed)")
    fig.suptitle("Shot-based kernel estimation (AerSimulator, sampling noise only); "
                 f"mean ± sample std over {len({r['seed'] for r in rows})} seeds", y=1.04)
    _save(fig, out / "shot_kernel_estimation.png")
