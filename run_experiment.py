"""Run the study.

    python run_experiment.py            full benchmark: 10 seeds, all sweeps  (writes results/)
    python run_experiment.py --quick    lightweight check: 3 seeds, reduced sweeps (writes results_quick/)

The quick mode exercises exactly the same code path with smaller settings; its numbers
are NOT the reference results and it never overwrites results/.
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from importlib.metadata import version
from pathlib import Path

from quantum_entanglement_ml import plots
from quantum_entanglement_ml.experiment import (LAMBDAS, SCALES, SEEDS, aggregate, run_benchmark,
                                                run_lambda_sweep, run_scale_sweep, summarize_benchmark)
from quantum_entanglement_ml.shot_experiment import N_TRAIN, SHOTS, aggregate_shots, run_shot_experiment

ROOT = Path(__file__).parent
FULL = dict(out=ROOT / "results", seeds=SEEDS, lambdas=LAMBDAS, scales=SCALES, shots=SHOTS, n_train=N_TRAIN)
QUICK = dict(out=ROOT / "results_quick", seeds=SEEDS[:3], lambdas=(0.0, 0.5, 1.0), scales=(0.5, 1.0),
             shots=(256, 1024), n_train=20)


def environment() -> dict:
    pkgs = ["qiskit", "qiskit-aer", "qiskit-machine-learning", "scikit-learn", "numpy", "scipy", "matplotlib"]
    return {"python": platform.python_version(), **{p: version(p) for p in pkgs}}


def print_benchmark(title, summ):
    print(f"\n{title}: test accuracy, mean ± sample std over {len(summ['seeds'])} seeds")
    for n in summ["mean"]:
        print(f"  {n:26s} {summ['mean'][n]:.3f} ± {summ['std_ddof1'][n]:.3f}")
    p = summ["paired_zz_minus_noent"]
    print(f"  paired ZZ - no-ent: {p['mean']:+.3f} ± {p['std_ddof1']:.3f}  "
          f"(ZZ better/tie/worse on {p['seeds_zz_better']}/{p['ties']}/{p['seeds_zz_worse']} seeds)")


def main(quick: bool = False):
    cfg = QUICK if quick else FULL
    out, seeds = cfg["out"], cfg["seeds"]
    out.mkdir(exist_ok=True)
    t0 = time.time()
    print(f"Mode: {'QUICK (reduced settings)' if quick else 'FULL'}; seeds = {list(seeds)}")

    # 1. main benchmark: fixed bandwidth, only C selected by inner CV
    main_res = run_benchmark(seeds, tuned=False)
    main_sum = summarize_benchmark(main_res)
    print_benchmark("MAIN BENCHMARK (fixed bandwidth, C by inner CV)", main_sum)

    # 2. tuned benchmark: bandwidth and C selected by inner CV on training data only
    tuned_res = run_benchmark(seeds, tuned=True)
    tuned_sum = summarize_benchmark(tuned_res)
    print_benchmark("TUNED BENCHMARK (bandwidth and C by inner CV, training data only)", tuned_sum)

    # 3. exploratory sweeps (fixed settings per row, no selection on test accuracy)
    lam_rows =run_lambda_sweep(seeds, cfg["lambdas"])
    lam_agg= aggregate(lam_rows, "lam", ["test_accuracy", "mean_entropy", "alignment", "offdiag_mean"])
    print("\nLAMBDA SWEEP (exploratory)")
    for lam, a in lam_agg.items():
        print(f"  lam={lam:>5}: acc {a['test_accuracy']['mean']:.3f} ± {a['test_accuracy']['std_ddof1']:.3f}  "
              f"H {a['mean_entropy']['mean']:.3f}  align {a['alignment']['mean']:.3f}  "
              f"offdiag {a['offdiag_mean']['mean']:.3f}")

    sc_rows =run_scale_sweep(seeds, cfg["scales"])
    sc_agg = aggregate(sc_rows, "scale", ["acc_zz", "acc_noent", "acc_rbf", "mean_entropy_zz"])
    print("\nSCALE SWEEP (exploratory)")
    for s, a in sc_agg.items():
        print(f"  s={s:>5}: ZZ {a['acc_zz']['mean']:.3f}  noEnt {a['acc_noent']['mean']:.3f}  "
              f"RBF {a['acc_rbf']['mean']:.3f}  H_zz {a['mean_entropy_zz']['mean']:.3f}")

    # 4. shot-based kernel estimation (Aer, sampling noise only)
    shot_rows,shot_example = run_shot_experiment(seeds,cfg["shots"], cfg["n_train"])
    shot_agg = aggregate_shots(shot_rows)
    print(f"\nSHOT-BASED KERNEL ESTIMATION ({cfg['n_train']} training samples,AerSimulator, "
          "sampling noise only)")
    for m, d in shot_agg.items():
        for s_, a in d.items():
            print(f"  {m:24s} shots={s_:>5}: RMSE {a['kernel_rmse']['mean']:.4f} "
                  f"(binomial {a['expected_rmse']['mean']:.4f})  acc exact {a['acc_exact']['mean']:.3f} "
                  f"shots(clip) {a['acc_shots_clip']['mean']:.3f} ± {a['acc_shots_clip']['std_ddof1']:.3f}  "
                  f"min eig {a['min_eig_raw']['mean']:.3f}")

    summary = {
        "mode": "quick" if quick else "full",
        "environment": environment(), "seeds": list(seeds),
        "main_benchmark": main_sum, "tuned_benchmark": tuned_sum,
        "lambda_sweep": {"aggregate": lam_agg, "rows": lam_rows},
        "scale_sweep": {"aggregate": sc_agg, "rows": sc_rows},
        "shot_kernel": {"n_train": cfg["n_train"], "aggregate": shot_agg, "rows": shot_rows},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    plots.plot_circuits(out)
    plots.plot_decision_boundaries(main_res[0], out)
    plots.plot_accuracy(main_sum, tuned_sum, out)
    plots.plot_entropy_hist(main_res, out)
    plots.plot_kernels(main_res[0], out)
    plots.plot_lambda_sweep(lam_rows, main_sum, out)
    plots.plot_scale_sweep(sc_rows, out)
    plots.plot_shot_kernel(shot_rows, shot_example, out)
    print(f"\nDone in {time.time() - t0:.0f} s. Figures and summary.json written to {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="lightweight run (3 seeds, reduced sweeps)")
    main(ap.parse_args().quick)
