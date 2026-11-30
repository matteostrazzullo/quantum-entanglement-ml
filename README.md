# Does Quantum Entanglement Improve Machine Learning?

Comparison of a classical RBF-SVM with quantum-kernel SVMs (`QSVC`) built on two 2-qubit feature maps,
with and without ZZ entangling interactions, on the `make_moons` dataset. Entanglement of the encoded
states is measured with the von Neumann entropy of a reduced qubit state. Kernels are computed locally by
exact statevector simulation; one additional experiment estimates the kernel from finite measurement
samples (shots).

## Main Findings

All accuracies are test accuracies on 30 held-out points, mean ± sample standard deviation (ddof = 1) over
10 seeds. No statistical test was performed; differences are described, not tested.

1. **Fixed bandwidth (main benchmark).** RBF-SVM 0.937 ± 0.051, QSVC without entanglement 0.707 ± 0.103,
   QSVC with ZZ 0.690 ± 0.057. The paired difference ZZ − no-entanglement is −0.017 ± 0.128; ZZ is higher on
   2 of 10 seeds and lower on 8. The mean difference is small compared with its seed-to-seed spread.
2. **Bandwidth selected on training data (tuned benchmark).** RBF 0.943 ± 0.047, no entanglement
   0.937 ± 0.048, ZZ 0.913 ± 0.061. Once the input scale is chosen by cross-validation, both quantum kernels
   are close to the RBF; ZZ is not better than the product kernel (paired difference −0.023 ± 0.065).
3. **Entanglement is present but varies with the input.** Mean entropy of the ZZ map is 0.35–0.41 bit per seed
   per seed; about 2 % of samples are numerically separable. The non-entangling map gives
   entropy < 10⁻¹⁰ for every sample.
4. **More entanglement does not imply higher accuracy.** In the λ sweep the mean entropy is almost constant
   (0.36–0.40 bit) for λ ≥ 0.25 while the accuracy ranges from 0.883 to 0.620. Changing λ also changes the
   kernel itself (off-diagonal values, target alignment), so the sweep does not isolate entanglement as a cause.
5. **Shot-based kernel estimation** (30 training samples, noiseless sampling): the RMSE of the estimated kernel
   follows the binomial prediction (≈ 1/√shots), every finite-shot Gram matrix had negative eigenvalues, and
   the accuracy differences relative to the exact kernel are within the seed-to-seed variation.
6. **No quantum advantage is shown or claimed.** Everything is simulated classically on 2 qubits, and the
   classical baseline is at least as accurate.

## Environment

Tested on Windows 11, Python 3.12.10 (recorded in `results/summary.json`, key `environment`):

| package | version | role |
|---|---|---|
| qiskit | 1.4.2 | circuits, `Statevector`, `partial_trace`, `entropy` |
| qiskit-machine-learning | 0.8.4 | `FidelityStatevectorKernel`, `QSVC`, `BaseKernel` |
| qiskit-aer | 0.17.2 | `AerSimulator`, **only** in the shot-based experiment |
| scikit-learn / numpy / scipy / matplotlib | 1.9.1 / 2.4.6 / 1.15.3 / 3.11.2 | data, SVM, linear algebra, plots |

The versions match the Qiskit environment used by the course laboratories (Qiskit 1.4.2, Aer 0.17). Newer
Qiskit releases (2.x) were not tested with this project; `qiskit-machine-learning` 0.8 is pinned accordingly.
Statevector kernels and entropies use `qiskit.quantum_info` and do not use Aer.

Three different kinds of noise appear in this project and should not be confused:

- *dataset noise*: Gaussian noise (std 0.2) added to the `make_moons` coordinates (classical);
- *shot (sampling) noise*: finite number of measurements, simulated only in the shot-based experiment;
- *physical gate / readout / decoherence noise*: **not simulated anywhere** (no noise model is used).

## Usage

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m pytest -q                        # 47 tests, about 2.5 min
.\.venv\Scripts\python run_experiment.py                   # full benchmark, about 10 min, writes results/
.\.venv\Scripts\python run_experiment.py --quick           # lightweight run, about 2 min, writes results_quick/
```

The quick mode runs the same code with 3 seeds, 3 λ values, 2 data scales and 256/1024 shots on 20 training
samples. Its numbers are not the reference results and `results/` is never overwritten by it.

```
quantum_entanglement_ml/
  data.py             make_moons, stratified split (raw features), scaler factory
  feature_maps.py     the two 2-qubit circuits, with ZZ strength lambda
  entanglement.py     partial_trace + von Neumann entropy (base 2)
  models.py           fold-local scaling, model selection, RBF-SVM and QSVC
  kernel_stats.py     kernel-target alignment, off-diagonal statistics
  experiment.py       main/tuned benchmarks, lambda sweep, scale sweep
  shot_kernel.py      measurement-based kernel estimator (Aer) + PSD handling
  shot_experiment.py  shot-count experiment
  plots.py            figures
run_experiment.py     entry point         tests/     automated tests         results/    figures, summaries
```

## Method

**Feature maps.** For x = (x₀, x₁), per repetition (reps = 2): `H` on both qubits, `P(2xᵢ)` on qubit i and,
for the entangling map only, `CX · P(2λ(π−x₀)(π−x₁)) · CX`. For λ = 1 this is Qiskit's linear `zz_feature_map`
(checked in a test). The non-entangling map is a product circuit; for λ = 0 the CX gates cancel and the
entangling circuit reproduces the non-entangling states exactly (tested).

**Fidelity kernel.** k(x, y) = |⟨φ(x)|φ(y)⟩|². It is symmetric, k(x, x) = 1, in [0, 1] and positive semidefinite;
`QSVC` trains an SVM on the Gram matrix. For the product circuit k factorises into two one-qubit fidelities
(tested).

**Entanglement measure.** For the pure two-qubit state |φ(x)⟩ the von Neumann entropy of the reduced state of
qubit 0, S = −Tr[ρ log₂ ρ], is 0 for product states and 1 bit for Bell states. It is checked against an
independent Schmidt-decomposition calculation.

**Preprocessing and model selection (identical for all three classifiers).**

- `make_split` returns raw features; a stratified 70/30 split fixes train and test sets per seed.
- Min-max scaling to [0, bw·π] is fitted on the training partition only: on the inner training fold in every
  cross-validation fold, on the full outer training set for the final model. The test set is only transformed.
- The RBF width γ = bw / (n_features · Var(X_scaled)) is computed from the same training partition
  (`bw` = 1 is sklearn's `gamma='scale'`).
- Hyper-parameters are chosen by 3-fold stratified CV on the training set; the folds are identical for all
  classifiers. Ties go to the first grid entry.
- The final quantum classifier is `QSVC(quantum_kernel=FidelityStatevectorKernel(...))`.

**Three separated parts.**

| part | what is selected | data used for selection |
|---|---|---|
| Main benchmark | C ∈ {0.1, 1, 10, 100} only; quantum data range [0, π], RBF γ = `scale` | inner CV, training data only |
| Tuned benchmark (hyper-parameter selection) | C and bandwidth: quantum scale ∈ {0.25, 0.5, 1, 2}, RBF γ-multiplier ∈ {0.25, 0.5, 1, 2, 4} | inner CV, training data only |
| Exploratory analyses | nothing is selected on test accuracy: fixed settings per row (λ values, data scales, shot counts) | descriptive only |

Seeds: 7, 42, 123, 0, 1, 2, 3, 4, 5, 6. Each seed draws a new dataset and split; within a seed all models see
identical data. With 30 test points one sample is 3.3 percentage points.

## Results

### Main benchmark and tuned benchmark (test accuracy)

| seed | RBF | no ent. | ZZ | | RBF (tuned) | no ent. (tuned) | ZZ (tuned) |
|---:|---:|---:|---:|---|---:|---:|---:|
| 7 | 0.900 | 0.733 | 0.667 | | 0.867 | 0.867 | 0.867 |
| 42 | 0.967 | 0.700 | 0.633 | | 0.967 | 0.967 | 0.833 |
| 123 | 0.900 | 0.533 | 0.733 | | 0.933 | 0.900 | 0.900 |
| 0 | 1.000 | 0.800 | 0.767 | | 1.000 | 1.000 | 0.967 |
| 1 | 0.967 | 0.733 | 0.700 | | 0.933 | 0.967 | 0.833 |
| 2 | 0.933 | 0.833 | 0.700 | | 1.000 | 0.967 | 0.967 |
| 3 | 0.867 | 0.767 | 0.633 | | 0.900 | 0.900 | 0.867 |
| 4 | 0.967 | 0.767 | 0.700 | | 0.933 | 0.900 | 0.933 |
| 5 | 0.867 | 0.533 | 0.767 | | 0.900 | 0.900 | 0.967 |
| 6 | 1.000 | 0.667 | 0.600 | | 1.000 | 1.000 | 1.000 |
| **mean ± std** | **0.937 ± 0.051** | **0.707 ± 0.103** | **0.690 ± 0.057** | | **0.943 ± 0.047** | **0.937 ± 0.048** | **0.913 ± 0.061** |

Figures: `accuracy_comparison.png`, `decision_boundaries.png` (seed 7), `kernel_heatmaps.png` (seed 7),
`entanglement_entropy_hist.png`, `circuit_no_entanglement.png`, `circuit_zz_entanglement.png`.

### λ sweep (exploratory, ZZ interaction strength)

Same split and preprocessing for every λ (data range [0, π]); C by inner CV. λ = 0 is the non-entangling kernel.

| λ | test accuracy | mean entropy [bit] | target alignment (train) | mean off-diagonal kernel |
|--:|---:|---:|---:|---:|
| 0 | 0.707 ± 0.103 | 0.000 | 0.039 | 0.426 |
| 0.25 | 0.883 ± 0.053 | 0.403 | 0.184 | 0.300 |
| 0.5 | 0.857 ± 0.057 | 0.364 | 0.174 | 0.299 |
| 1 | 0.690 ± 0.057 | 0.363 | 0.079 | 0.307 |
| 2 | 0.620 ± 0.132 | 0.369 | 0.056 | 0.286 |

Figure: `lambda_sweep.png`. Entropy jumps from 0 to about 0.4 bit as soon as λ > 0 and stays nearly flat, while
accuracy and kernel alignment change by large amounts. The kernel changes in several respects at once
(entanglement, off-diagonal level, alignment), so these data cannot attribute the accuracy change to entanglement
alone. For comparison, the non-entangling map with a smaller data range (scale sweep below, s = 0.5) reaches
0.937, i.e. bandwidth has an effect at least as large as that of λ.

### Data-scale sweep (exploratory)

Data range [0, s·π], λ = 1, C by inner CV. The RBF kernel does not depend on s (min-max scaling with
`gamma='scale'`), so its column is constant by construction.

| s | ZZ | no ent. | RBF | mean entropy (ZZ) |
|--:|---:|---:|---:|---:|
| 0.25 | 0.933 | 0.880 | 0.937 | 0.179 |
| 0.5 | 0.913 | 0.937 | 0.937 | 0.138 |
| 1 | 0.690 | 0.707 | 0.937 | 0.363 |
| 2 | 0.500 | 0.520 | 0.937 | 0.278 |

Figure: `entanglement_vs_accuracy_sweep.png`. For the ZZ map the two highest accuracies occur at the two lowest
mean entropies (0.138 and 0.179 bit).

### Shot-based kernel estimation (exploratory)

For each pair (x, y) the circuit `U(x)` followed by `U(y)†` is measured on all qubits; the relative frequency of
the all-zero outcome estimates k(x, y), because P(00) = |⟨φ(y)|φ(x)⟩|². The circuits run on
`qiskit_aer.AerSimulator` without a noise model, so **only sampling noise is simulated**; real-hardware errors
(gate, readout, decoherence, crosstalk) are not modelled. This follows the measurement-and-counts workflow
practised in the Qiskit laboratories (build a circuit, measure, run on Aer with a given number of shots,
analyse the counts) and replaces direct statevector access with measurable quantities.

Setup: per seed, a stratified subset of 30 training samples and the 30 test samples; scaler and C taken from the
exact-kernel model on the same subset, so exact and shot-based models differ only by the kernel estimation.
Each unordered pair is measured once and cached; k̂(x, x) = 1 is set without running a circuit.

**Positive semidefiniteness.** The finite-shot Gram matrix is a noisy version of a matrix whose exact rank is at
most 16 (4-dimensional Hilbert space), so it has negative eigenvalues. Handling used in `QSVC`: eigenvalue
clipping of the training matrix, K_psd = V₊Λ₊V₊ᵀ (the Frobenius-closest PSD matrix), and for the test-train
kernel K_test·V₊V₊ᵀ, the same projection onto the retained eigenspace. Both maps are the identity on the exact
kernel (tested). The unclipped matrix is also evaluated with a precomputed-kernel SVC for comparison.

| model | shots | kernel RMSE (binomial prediction) | acc. exact kernel | acc. shots, clipped | acc. shots, unclipped | agreement with exact predictions | min. eigenvalue of raw K̂ |
|---|--:|---|---:|---:|---:|---:|---:|
| ZZ | 256 | 0.0245 (0.0246) | 0.687 | 0.683 ± 0.063 | 0.693 | 0.937 | −0.168 |
| ZZ | 1024 | 0.0124 (0.0123) | 0.687 | 0.690 ± 0.077 | 0.687 | 0.963 | −0.084 |
| ZZ | 4096 | 0.0061 (0.0062) | 0.687 | 0.700 ± 0.082 | 0.687 | 0.973 | −0.040 |
| no ent. | 256 | 0.0251 (0.0249) | 0.673 | 0.660 ± 0.098 | 0.630 | 0.873 | −0.193 |
| no ent. | 1024 | 0.0124 (0.0125) | 0.673 | 0.677 ± 0.112 | 0.653 | 0.910 | −0.092 |
| no ent. | 4096 | 0.0061 (0.0062) | 0.673 | 0.693 ± 0.081 | 0.703 | 0.940 | −0.042 |

Figure: `shot_kernel_estimation.png`. Observations: the kernel error halves when the shots are quadrupled, as
expected for binomial sampling; the estimator is unbiased to within 3·10⁻⁴; the agreement of the predicted
labels with the exact-kernel model increases with the number of shots; accuracy differences between estimated and
exact kernels are far smaller than the seed-to-seed standard deviations, so no accuracy trend with shots or
benefit of clipping can be claimed from these data. The accuracies here (30 training samples) are not comparable
with the main benchmark (70 training samples).

## Limitations

- Small data: 100 samples, 30 test points per seed, one dataset family and one noise level. Differences of a few
  percentage points are within the observed seed-to-seed variation. No hypothesis test was run.
- The main benchmark uses a fixed bandwidth that favours the RBF model (whose γ adapts to the data); the tuned
  benchmark removes this asymmetry but the quantum and RBF grids are not identical in form.
- The λ sweep and the data-scale sweep are exploratory and use fixed settings; they change the whole kernel, not
  only the entanglement.


## Next Implementation

- **Jupyter Notebook version:** Convert the current Python implementation into an interactive notebook (`.ipynb`), combining quantum circuits, code, visualizations and experimental results with step-by-step explanations to make the project easier to explore and reproduce.
- Quantum Neural Network (QNN): Implement a variational quantum classifier (VQC) with and without entangling gates, comparing its performance with the existing QSVC and classical SVM models.




