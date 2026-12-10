# Learning the Burgers Solution Operator

**ESE 4020 — Final Project (Topic 12)**  
Leo Zhou and Sudarshan Padmanaban

## Overview

This project investigates how the amount of training data affects the accuracy of machine learning models for predicting solutions to the one-dimensional viscous Burgers equation. Our main objective is to determine when DeepONet outperforms ridge-regularized principal component regression (ridge-PCR). We also consider ordinary PCR and PCA-MLP to examine the role of nonlinearity and dimensionality reduction, and compare the computational costs of all four models.

## Dataset

We consider the periodic Burgers equation

$$u_t + u u_x = \nu u_{xx}, \qquad x\in[0,1), \qquad \nu=0.01,$$

and learn the mapping from the initial condition $u(x,0)$ to the solution $u(x,0.25)$. Initial conditions are generated using five Fourier modes:

$$u_0(x)=0.25\sum_{k=1}^{5}\frac{a_k\sin(2\pi kx)+b_k\cos(2\pi kx)}{k},$$

where the coefficients are independent standard normal random variables. We solve the PDE using a finite-volume scheme with Rusanov flux, centered diffusion differences, and forward Euler time integration on a periodic grid of 256 cells. The solutions are downsampled to 64 points.

The dataset contains 1,200 independent input-output pairs: 800 for training, 200 for validation, and 200 for testing. A grid-refinement study on 24 additional initial conditions gives a median relative discrepancy of 0.00474 between the 256- and 512-cell solutions.

## Methods

| Model | Description |
| --- | --- |
| PCR | Linear regression between input and output PCA scores. |
| Ridge-PCR | PCR with an L2 penalty on regression coefficients. |
| PCA-MLP | A neural network mapping input PCA scores to output PCA scores. |
| DeepONet | Branch and trunk networks whose outputs are combined to predict the solution at a spatial coordinate. |

All models use the same training subsets of sizes 50, 100, 200, 400, and 800, with five seeds (4020–4024). PCR and ridge-PCR use five-fold cross-validation for model selection; DeepONet and PCA-MLP use an internal 80/20 training split. Preprocessing is fitted only on the corresponding training data, and the test set is reserved for final evaluation.

Performance is measured using the mean per-function relative L2 error. Paired 95% confidence intervals are computed by averaging model error differences across the five runs and resampling the 200 test functions 10,000 times with the fitted models held fixed.

## Results

Mean relative L2 test error (lower is better):

| Training pairs | PCR | Ridge-PCR | PCA-MLP | DeepONet |
| ---: | ---: | ---: | ---: | ---: |
| 50 | 0.364055 | **0.362725** | 0.440808 | 0.395114 |
| 100 | 0.342739 | 0.342738 | 0.280430 | **0.253410** |
| 200 | 0.323528 | 0.323528 | 0.166649 | **0.162177** |
| 400 | 0.315512 | 0.315512 | **0.090519** | 0.097253 |
| 800 | 0.313236 | 0.313236 | **0.044559** | 0.075545 |

![Test learning curves and paired differences](results/final_evaluation/final_key_figure.png)

The paired comparison between DeepONet and ridge-PCR gives the following results. Negative differences favor DeepONet.

| Training pairs | Mean difference | 95% confidence interval |
| ---: | ---: | ---: |
| 50 | 0.032388 | [0.024416, 0.040623] |
| 100 | -0.089329 | [-0.097160, -0.081635] |
| 200 | -0.161351 | [-0.169635, -0.153204] |
| 400 | -0.218259 | [-0.226313, -0.210232] |
| 800 | -0.237690 | [-0.246617, -0.229070] |

Ridge-PCR performs best with 50 training pairs, while 100 is the smallest tested size at which DeepONet outperforms ridge-PCR. PCA-MLP achieves the lowest mean error at 400 and 800 training pairs, with approximately 41% lower error than DeepONet at the largest training size.

### Computational efficiency

We benchmarked the models at 800 training pairs using one CPU thread on macOS (ARM64). Inference times are measured on fixed validation inputs after warm-up; training times exclude dataset generation.

| Method | Hyperparameter search (s) | Final fit (s) | Single query (ms) | Batch of 32 (ms/function) |
| --- | ---: | ---: | ---: | ---: |
| Numerical solver | — | — | 23.910 | 2.157 |
| PCR | 0.054 | 0.007 | 0.119 | 0.00417 |
| Ridge-PCR | 0.142 | 0.006 | 0.119 | 0.00414 |
| PCA-MLP | 21.690 | 4.080 | 0.0398 | 0.00292 |
| DeepONet | 15.396 | 8.487 | 0.208 | 0.00800 |

PCA-MLP achieves approximately 600 times faster single-query inference than the numerical solver and 5.23 times faster inference than DeepONet under these benchmark conditions. Although its final fit is faster than DeepONet's, its hyperparameter search takes longer.

## Reproducing the experiments

The experiments use Python 3.12.6. To reproduce them from scratch, work in a fresh copy of the project without the existing `data/` and `results/` directories. From the project directory, set up the environment and run:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -m unittest discover -s tests -v

python operator_baselines.py generate
python operator_baselines.py baselines
python operator_deeponet.py --compare-baselines
python operator_pca_mlp.py
python operator_final_evaluation.py --check-only
python operator_final_evaluation.py
python operator_benchmark.py --include-tuning
```

To verify the archived models without retraining or accessing the test set, run `python operator_final_evaluation.py --check-only` in the original project directory. Use a separate `--out` directory when repeating the final evaluation or benchmark alongside existing results.

After generating the data and training the models, open `explore_burgers_data.ipynb` with the project environment as its kernel and run all cells. The notebook contains dataset visualizations, Fourier analysis, PCA rank sensitivity, explained variance, and reconstruction diagnostics.

## Project structure

| Path | Contents |
| --- | --- |
| `operator_baselines.py` | Dataset generation, numerical solver, PCR and ridge-PCR. |
| `operator_deeponet.py` | DeepONet training and baseline comparisons. |
| `operator_pca_mlp.py` | PCA-MLP training and rank sensitivity analysis. |
| `operator_final_evaluation.py` | Held-out test evaluation and paired bootstrap. |
| `operator_benchmark.py` | Training and inference benchmarks. |
| `explore_burgers_data.ipynb` | Exploratory analysis and PCA diagnostics. |
| `tests/` | Unit tests. |
| `data/` | Training, validation, and test datasets. |
| `results/` | Configurations, checkpoints, figures, and experimental results. |

The main results are in [`results/final_evaluation/`](results/final_evaluation/) and [`results/benchmark/`](results/benchmark/). These directories contain the final CSV tables, figures, and experimental manifests. The remaining result directories contain numerical validation, PCA analyses, training histories, and model checkpoints.

## Reproducibility and limitations

The original experimental workflow was reproduced in a fresh Python environment on the same machine. The maximum absolute discrepancies in mean test error and run standard deviation were $1.11\times10^{-16}$ and $1.01\times10^{-16}$, respectively. All paired bootstrap results also agreed within a relative tolerance of $10^{-10}$ and an absolute tolerance of $10^{-12}$. The experimental manifests retain the checksums of the original source files, which may differ from the current implementation.

Our conclusions are limited to the initial-condition distribution, viscosity, final time, and spatial grid considered here. The bootstrap intervals quantify test-function uncertainty conditional on the fitted models, not variability from independently generated training datasets. The runtime measurements are specific to our implementation and hardware.

## AI assistance

ChatGPT was used to assist with experimental planning, code generation and debugging, model implementation, statistical analysis, benchmarking, and documentation refinement.
