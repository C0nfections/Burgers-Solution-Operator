# ESE 4020 — Learning the Burgers Solution Operator

**Topic 12 | Leo Zhou and Sudarshan**

## Research question

At what training sample size does DeepONet outperform ridge-regularized principal component regression (ridge-PCR) when predicting solutions of the one-dimensional viscous Burgers equation? We also compare ordinary PCR and a nonlinear PCA-MLP baseline to investigate whether a learned nonlinear coefficient map with fixed PCA bases can compete with DeepONet. We evaluate accuracy, sample efficiency, statistical uncertainty, PCA rank sensitivity, and computational cost.

## Problem and dataset

We approximate the operator mapping an initial velocity profile `u(x,0)` to its solution `u(x,0.25)` for the periodic PDE

$$u_t + u u_x = \nu u_{xx},\qquad x\in[0,1),\quad \nu=0.01.$$

Initial conditions are sampled from

$$u_0(x)=0.25\sum_{k=1}^{5}\frac{a_k\sin(2\pi kx)+b_k\cos(2\pi kx)}{k},$$

where all coefficients are independent standard normal random variables. The generator uses seed `4020`. It solves the conservative form of the PDE using a first-order Rusanov flux, centered second-order diffusion differences, and forward Euler time integration with adaptive CFL-limited steps. The solver uses 256 periodic grid cells; every fourth point is retained, giving 64 input and 64 output values per function. A separate set of 24 initial conditions is solved on 128, 256 and 512 cells for a grid-refinement check. Mean conservation and energy dissipation are also checked.

| Split      | Independent functions | Shape of each X and Y array |
| ---------- | --------------------: | --------------------------- |
| Training   |                   800 | 800 × 64                    |
| Validation |                   200 | 200 × 64                    |
| Test       |                   200 | 200 × 64                    |

Each NPZ file contains `X`, `Y`, `x`, `a`, `b`, and `sample_id`. All splits are at the function level, not the spatial-point level.

## Models and experimental design

Training sizes are `50, 100, 200, 400, 800`, with seeds `4020, 4021, 4022, 4023, 4024`. Smaller subsets are nested within each seed; all models use the same saved training IDs and row order. At N=800, all seeds use the same full training pool, although neural network training remains seed-dependent.

| Model     | Description                                                                                                                    | Model selection                                                                                     |
| --------- | ------------------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------- |
| PCR       | Separate input/output PCA and multi-output linear coefficient regression                                                       | Five-fold CV within training subset; input ranks 2,4,6,8,10 and output ranks 4,8,12,16,24,32        |
| Ridge-PCR | PCR with L2 penalty on regression coefficients                                                                                 | Same CV and ranks; alpha in 1e-6,1e-4,1e-2,1,100                                                    |
| DeepONet  | Branch network on 64 input sensors and trunk network on periodic sine/cosine coordinate features; dot product plus scalar bias | Inner 80/20 training split selects learning rate and epoch; refit on all N functions                |
| PCA-MLP   | Nonlinear MLP mapping input PCA scores to output PCA scores, followed by inverse PCA                                           | Same inner split; input rank 10, output ranks 8,16,32; selects output rank, learning rate and epoch |

Both neural models use two hidden layers of width 128 with tanh activations by default; DeepONet has latent dimension 64. The training scripts default to Adam, learning rates 0.001 and 0.0003, batch size 32, at most 400 tuning epochs, early stopping patience 40, and one CPU thread. Fitted models use the selected epoch count on the full training subset. Consult the saved `results/deeponet/config.json` and `results/pca_mlp/config.json` for the actual run arguments; if they differ from defaults, pass those arguments when reproducing the original run.

PCA bases and scaling parameters are fit only on the relevant fitting subset, including during inner model selection. The external validation split is used for development and prediction checks. The test data are not used to select hyperparameters or refit any model.

The metric is the mean per-function relative L2 error:

$$E=\frac{1}{M}\sum_{i=1}^{M}\frac{\|\widehat{Y}_i-Y_i\|_2}{\|Y_i\|_2}.$$

The final evaluation restores neural weights, refits the linear models using frozen hyperparameters and verifies their saved validation predictions before opening the test split. Learning curves show the mean and one standard deviation across the five runs. Paired 95% percentile bootstrap intervals use 10,000 resamples (seed 4020) of the 200 test functions, averaging paired model differences over the five seeds before resampling. These are pointwise intervals conditional on the fitted models; they do not capture uncertainty from entirely new training datasets or provide simultaneous coverage across comparisons.

## Installation

The recorded benchmark environment is Python **3.12.6**, macOS 15.4.1, ARM64. The core package versions in `requirements.txt` match the recorded benchmark manifest. Additional notebook/runtime dependencies are listed without exact pins because the manifest does not record their versions.

For a clean reproduction, use a separate copy of the project containing the five Python scripts, this README, `requirements.txt`, the `tests/` directory, and the exploration notebook, without the original `data/` or `results/` directories. Use Python 3.12.6 if available. From the project root on macOS/Linux:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

On Windows, activate with `.venv\Scripts\activate` instead. In VS Code, select the virtual environment as the Python interpreter and notebook kernel. If using the existing working environment, do not reinstall packages merely to record them. Capture the original installed versions with:

```bash
python -m pip freeze > environment_snapshot.txt
```

Exact package availability and numerical reproducibility can vary by platform. Use the recorded environment for the closest match; document any substitutions. A fresh installation and full rerun on the original machine have been completed successfully; see the verification results below. Reproduction on another machine or by another person has not been established.

## Reproduce the experiments

Run these commands in order from the project root in the fresh copy (the commands below use the scripts' defaults):

```bash
# 0. Run the included unit tests.
python -m unittest discover -s tests -v

# 1. Generate the dataset and run numerical checks.
python operator_baselines.py generate

# 2. Fit the full-data linear baselines and generate CV rank heatmaps.
python operator_baselines.py baselines

# 3. Train DeepONet and matched PCR / ridge-PCR learning curves.
python operator_deeponet.py --compare-baselines

# 4. Train PCA-MLP on exactly the same saved subsets.
python operator_pca_mlp.py

# 5. Verify all frozen models against saved validation predictions.
python operator_final_evaluation.py --check-only

# 6. Evaluate frozen models on the held-out test set and bootstrap differences.
python operator_final_evaluation.py

# 7. Benchmark training, tuning and inference costs at N=800.
python operator_benchmark.py --include-tuning
```

Use the corrected baseline implementation (the file previously distributed as `operator_baselines_fixed.py` must be named `operator_baselines.py`). The generation and training/evaluation/benchmark scripts protect existing datasets or nonempty output directories; do not use `--overwrite` on your original dataset. The baseline-only command can regenerate its own reports and plots. If you only want to verify previously saved models, run `python operator_final_evaluation.py --check-only` in the original project; this does not open the test data or retrain the neural networks. Use a new `--out` directory for repeat final evaluations and benchmarks; when changing upstream output directories, also pass the corresponding `--deep-results`, `--mlp-results`, and `--final-results` arguments downstream as applicable.

For the exploration notebook, open `explore_burgers_data.ipynb` in VS Code from the project root after the data and PCA-MLP results exist. Select the fresh `.venv/bin/python` interpreter as the notebook kernel (Python 3.12.6 in the verified reproduction). Install dependencies through `requirements.txt`, not through notebook cells. Restart the kernel, run all cells in order, and save the notebook. Use `%matplotlib inline` after importing `operator_baselines` if its non-interactive Matplotlib backend prevents inline display. The notebook includes input/output examples, Fourier spectra, cumulative explained variance, rank sensitivity, and PCA reconstruction diagnostics. PCA reconstruction of validation targets is a representation diagnostic, not a deployable prediction or test score. Save notebook figures explicitly if needed for the report.

## Files and outputs

```text
burgers_operator_checkpoint/
├── README.md
├── requirements.txt
├── environment_snapshot.txt
├── tests/
├── operator_baselines.py
├── operator_deeponet.py
├── operator_pca_mlp.py
├── operator_final_evaluation.py
├── operator_benchmark.py
├── explore_burgers_data.ipynb
├── data/
│   ├── train.npz
│   ├── validation.npz
│   ├── test_locked.npz
│   └── manifest.json
└── results/
    ├── numerical_validation.json
    ├── pcr_cv_results.csv
    ├── pcr_checkpoint_result.json
    ├── baseline_rank_cv_results.csv
    ├── figures/
    ├── deeponet/
    ├── pca_mlp/
    ├── final_evaluation/
    └── benchmark/
```

| Output path (under `results/`)                                                                                                 | Contents                                                                                                                        |
| ------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------- |
| `figures/grid_convergence.png`                                                                                                 | Independent numerical grid-refinement check                                                                                     |
| `figures/rank_sensitivity_cv.png` / `.pdf`                                                                                     | Full-data PCR and ridge-PCR CV rank heatmaps, with best mean CV alpha for each ridge rank pair                                  |
| `baseline_rank_cv_results.csv`                                                                                                 | All 180 linear rank/penalty configurations and mean CV errors                                                                   |
| `deeponet/`                                                                                                                    | Config, validation details/summary/per-function CSVs, training histories, checkpoints, matched validation predictions and plots |
| `pca_mlp/`                                                                                                                     | Corresponding four-model validation results, checkpoints, rank scan, rank summary and sensitivity figure                        |
| `final_evaluation/test_summary.csv`                                                                                            | Test mean, run SD and number of runs for each model/size                                                                        |
| `final_evaluation/test_details.csv`                                                                                            | Per-run test errors                                                                                                             |
| `final_evaluation/test_per_function.csv`                                                                                       | Individual test-function errors                                                                                                 |
| `final_evaluation/test_predictions.npz`                                                                                        | Test predictions and sample IDs                                                                                                 |
| `final_evaluation/paired_bootstrap.csv`                                                                                        | Paired error differences and 95% intervals for four comparisons                                                                 |
| `final_evaluation/validation_reproduction.csv`                                                                                 | Frozen-model validation checks                                                                                                  |
| `final_evaluation/evaluation_manifest.json`                                                                                    | Evaluation settings, versions and input hashes                                                                                  |
| `final_evaluation/{test_learning_curves,paired_difference_ci,final_key_figure,all_paired_comparisons,test_examples}.{png,pdf}` | Final plots                                                                                                                     |
| `benchmark/{benchmark_summary,benchmark_details,timing_repetitions,search_details,validation_reproduction}.csv`                | Timing results and verification (search details require `--include-tuning`)                                                     |
| `benchmark/benchmark_manifest.json`                                                                                            | Benchmark settings, platform, versions and input hashes                                                                         |
| `benchmark/{training_time_comparison,inference_time_comparison,accuracy_runtime_tradeoff}.{png,pdf}`                           | Computational cost plots                                                                                                        |

Each neural experiment stores checkpoints under its `checkpoints/` subdirectory, and validation predictions are stored as `N{size}_seed{seed}_validation.npz`. Retain these files, the configuration JSONs and the validation details CSVs for checkpoint-based reproducibility. `--check-only` verifies saved-model predictions, not a full independent rerun.

## Main results

Mean relative L2 test error across the five runs (from `test_summary.csv`, rounded):

|    N |      PCR |    Ridge-PCR |      PCA-MLP |     DeepONet |
| ---: | -------: | -----------: | -----------: | -----------: |
|   50 | 0.364055 | **0.362725** |     0.440808 |     0.395114 |
|  100 | 0.342739 |     0.342738 |     0.280430 | **0.253410** |
|  200 | 0.323528 |     0.323528 |     0.166649 | **0.162177** |
|  400 | 0.315512 |     0.315512 | **0.090519** |     0.097253 |
|  800 | 0.313236 |     0.313236 | **0.044559** |     0.075545 |

DeepONet minus ridge-PCR is positive at N=50 and negative at every larger tested N. At N=800 the paired mean difference is -0.237690 (95% CI [-0.246617, -0.229070]); 100 is the smallest **tested** size favoring DeepONet. PCA-MLP has the lowest mean error at N=400 and N=800, with approximately 41% lower error than DeepONet at N=800. These results suggest that nonlinear coefficient regression is effective for this low-dimensional initial-condition distribution. They do not establish a causal explanation for the differences between neural architectures.

### Primary paired test comparison

The difference is DeepONet minus ridge-PCR. Negative values favor DeepONet; positive values favor ridge-PCR. The pointwise percentile intervals resample test functions with all fitted models fixed.

|    N | Mean difference | 95% CI lower | 95% CI upper | Favored model |
| ---: | --------------: | -----------: | -----------: | ------------- |
|   50 |        0.032388 |     0.024416 |     0.040623 | ridge-PCR     |
|  100 |       -0.089329 |    -0.097160 |    -0.081635 | DeepONet      |
|  200 |       -0.161351 |    -0.169635 |    -0.153204 | DeepONet      |
|  400 |       -0.218259 |    -0.226313 |    -0.210232 | DeepONet      |
|  800 |       -0.237690 |    -0.246617 |    -0.229070 | DeepONet      |

All five primary intervals exclude zero. The exact crossover sample size was not measured; 100 is the smallest tested size favoring DeepONet. The complete four-comparison table is available in `results/final_evaluation/paired_bootstrap.csv`.

## Computational cost

The benchmark uses CPU wall-clock time, one thread, N=800, five model seeds, one frozen refit per run, and seven inference timing repetitions per configuration. It times a fixed first validation function and first batch of 32 functions; it copies test errors from the final evaluation CSV and does not read the test NPZ. Checkpoint loading, imports, warm-up, training-data generation and file writes are excluded as appropriate; inference includes scaling, PCA, tensor conversion and reconstruction. The numerical solver includes periodic Fourier interpolation and downsampling. Timings are medians within repetitions and then across seeds for learned models. Search is measured separately and never changes frozen settings.

| Method           | Search (s) | Frozen refit (s) | Single query (ms) | Batch of 32 (ms/function) |
| ---------------- | ---------: | ---------------: | ----------------: | ------------------------: |
| Numerical solver |          — |                — |         23.910250 |                  2.157172 |
| PCR              |   0.053952 |         0.006751 |          0.118834 |                  0.004174 |
| Ridge-PCR        |   0.141979 |         0.005915 |          0.119119 |                  0.004136 |
| PCA-MLP          |  21.689878 |         4.079618 |          0.039842 |                  0.002917 |
| DeepONet         |  15.395925 |         8.487381 |          0.208362 |                  0.008002 |

In this implementation, PCA-MLP has the lowest test error and inference latency at N=800, with about 600× single-query speedup over the numerical solver and 5.23× lower single-query latency than DeepONet. PCA-MLP's frozen refit is cheaper than DeepONet's, but its wider tuning search makes its median combined search/refit time slightly higher (26.06 s versus 23.49 s). These are implementation- and hardware-specific results, not algorithmic complexity guarantees; optimized linear inference could reduce PCR overhead. The numerical solver is the reference, not an exact analytical solution. Surrogate predictions introduce approximation error, and training-data simulation costs would need to be included in a full end-to-end break-even analysis.

## Clean-environment reproducibility verification

The experimental workflow was reproduced from scratch in a sibling directory, `burgers_reproduction/`, using a fresh Python 3.12.6 virtual environment and the pinned core dependencies, without copying the original datasets, checkpoints or results. Dependency checks passed, and the workflow regenerated the data, retrained the models, evaluated the test set, recomputed the bootstrap intervals and reran the computational benchmark. The exploratory notebook was also rerun in the reproduction kernel, as reported by the author.

The original and regenerated `test_summary.csv` and `paired_bootstrap.csv` both passed `pandas.testing.assert_frame_equal` with `check_exact=False`, `rtol=1e-10` and `atol=1e-12`. The test summary comparison yielded:

| Column                         | Maximum absolute difference |
| ------------------------------ | --------------------------: |
| Training size                  |                           0 |
| Mean relative L2 test error    |                1.110223e-16 |
| Standard deviation across runs |                1.006140e-16 |
| Number of runs                 |                           0 |

The test-summary discrepancies are consistent with double-precision floating-point rounding. The paired bootstrap table passed the stated tolerance check. Computational runtimes are not expected to agree exactly. This verification establishes clean-environment reproducibility on the same machine, not independent replication by another researcher or validation on different hardware.

To repeat the numerical comparisons, run the following from the sibling reproduction directory after completing the workflow (adjust the original directory path if necessary):

```bash
python - <<'PYCODE'
from pathlib import Path
import pandas as pd

original = Path("../burgers_operator_checkpoint/results/final_evaluation")
reproduced = Path("results/final_evaluation")
for name in ("test_summary.csv", "paired_bootstrap.csv"):
    a = pd.read_csv(original / name)
    b = pd.read_csv(reproduced / name)
    pd.testing.assert_frame_equal(a, b, check_exact=False,
                                  rtol=1e-10, atol=1e-12)
    print(f"PASS: {name}")
    cols = a.select_dtypes(include="number").columns
    print((a[cols] - b[cols]).abs().max())
PYCODE
```

## Reproducibility and limitations

- Keep the held-out test set separate throughout model development. Do not tune architectures, ranks or penalties using its observed results.
- Compare regenerated test and CV summaries, paired intervals, and validation checks with the archived outputs. CPU/runtime and library differences can produce numerical variation; timings need not match exactly. Saved-model reproduction checks passed in the original environment, and the complete experimental workflow was subsequently rerun in a fresh environment on the same machine.
- The dataset uses one viscosity, one final time, one smooth Fourier initial-condition distribution, and a fixed 64-point evaluation grid. Generalization to other parameters, rougher initial conditions or unseen query grids was not tested.
- Bootstrap intervals quantify test-function variation conditional on the fitted models. Run SDs describe variation across the five specified runs, not independent confidence intervals; the linear models at N=800 use the same complete training pool.
- The benchmark uses fixed validation queries on one system; no statistical timing uncertainty claim is made. Training time excludes simulation of the dataset.

For provenance, keep `data/manifest.json`, both neural `config.json` files, the evaluation and benchmark manifests, and an environment snapshot alongside the original results. The benchmark manifest records hashes for the five Python scripts and its input data/checkpoints. Preserve historical manifests rather than rewriting them to match later edits.

Following the original final evaluation, `operator_baselines.py` was updated to improve the reproducibility of the cross-validation rank sensitivity figures. This accounts for the baseline script checksum difference in the historical evaluation manifest. Subsequent saved-model verification and clean-environment reproduction confirmed numerical agreement with the original experimental results.


## AI assistance and attribution

OpenAI ChatGPT assisted with experimental planning, code generation and debugging, model implementation, statistical evaluation, benchmarking, plotting, and documentation. The authors are responsible for reviewing the implementation and verifying the results and citations. The final paper should provide the full author names, actual individual contributions, verified references for the methods and software, and attribution for any external code adapted.
