<p align="center">
  <img src="assets/figures/logo.png" alt="SWAF-PINN logo" width="600">
</p>

<h1 align="center">SWAF-PINN</h1>
<p align="center">Auxiliary-Flux Physics-Informed Neural Networks for Shallow Water Flows with Variable Topography, Bed Friction, and Wet/Dry Fronts</p>

<p align="center">
Hamza Kamil<sup>1,*</sup> &nbsp;·&nbsp; Hasan Karjoun<sup>2</sup> &nbsp;·&nbsp; Mohammed Mestari<sup>2</sup>
</p>
<p align="center">
<sup>1</sup> Basque Center for Applied Mathematics (BCAM), Bilbao, Spain<br>
<sup>2</sup> 2IACS Laboratory, ENSET Mohammedia, Hassan II University of Casablanca, Morocco
</p>
<p align="center">
<a href="mailto:hkamil@bcamath.org">hkamil@bcamath.org</a> ·
<a href="mailto:karjoun@enset-media.ac.ma">karjoun@enset-media.ac.ma</a> ·
<a href="mailto:mestari@enset-media.ac.ma">mestari@enset-media.ac.ma</a>
</p>

<p align="center">
  <img alt="CI" src="https://github.com/Hamza-Kamil/SWAF-PINN/actions/workflows/ci.yml/badge.svg">
  <img alt="Python" src="https://img.shields.io/badge/python-3.11%2B-blue.svg">
  <img alt="JAX" src="https://img.shields.io/badge/JAX-0.9.1-orange.svg">
  <img alt="Status" src="https://img.shields.io/badge/status-under%20review-yellow.svg">
  <img alt="License" src="https://img.shields.io/badge/license-MIT-green.svg">
  <a href="https://doi.org/10.5281/zenodo.25452923"><img alt="Data DOI" src="https://zenodo.org/badge/DOI/10.5281/zenodo.25452923.svg"></a>
</p>

<p align="center">
<i>Paper not yet published. Details below will be updated once available.</i>
</p>

---

### Contents

- [Overview](#overview)
- [Installation](#installation)
- [Quickstart](#quickstart)
- [What `data.npy` is used for](#what-datanpy-is-used-for)
- [Config guideline](CONFIG_GUIDELINE.md)
- [How it works](#how-it-works)
- [Using your own example](#using-your-own-example)
- [Data & checkpoints](#data--checkpoints)
- [Numerical results](#numerical-results)
- [Results](#results)
- [Computational cost](#computational-cost)
- [Floating-point precision](#floating-point-precision)
- [Evaluation and plotting](#evaluation-and-plotting)
- [Repository structure](#repository-structure)
- [Contributing](CONTRIBUTING.md)
- [Citation](#citation)
- [License](#license)
- [Release info](#release-info)

---

## Overview

SWAF-PINN is a JAX-based physics-informed neural network solver for the one- and two-dimensional shallow water equations (SWEs) with variable bed topography, Manning bed friction, and wet/dry fronts. Solutions of the SWEs develop shocks (bores, hydraulic jumps) and wet/dry fronts, at which a standard strong-form PINN must differentiate the nonlinear flux through the predicted state and becomes ill-conditioned. SWAF-PINN keeps the strong-form residual and instead enlarges the network trial space:

- **Auxiliary flux.** Besides the free-surface elevation `w` and the velocity `u` (and `v` in 2D), the network predicts the physical flux itself. A flux-consistency loss ties this output to its analytic expression; hence, the flux divergence in the residual involves only first-order derivatives of predicted quantities, and the nonlinear flux is never differentiated through the state.
- **Positivity by construction.** The water depth is `h = softplus(w - b)`, which is positive for every value of the network parameters, without any penalty term.
- **Training that needs no labeled data.** Only the equations, the initial condition and the boundary conditions enter the loss, with gradient-norm adaptive loss weights, random Fourier features, and the SOAP optimizer.

The codebase includes the full training and evaluation pipelines, checkpointing, and plotting, exercised on ten benchmarks: five 1D problems (wet and dry dam-breaks, variable topography, a perturbed steady state, friction) and five 2D problems (a circular dam-break, a lake at rest, an oscillating flow in a parabolic bowl, frictional dam-breaks over a hump, and a laboratory dam-break over a triangular sill with real gauge measurements).

## Installation

To install the `swaf_pinn` library in editable mode along with its dependencies, run

```bash
pip install -e .
```

**GPU note:** To run on GPU, you will need the CUDA-specific JAX packages. Use `pip install -e ".[cuda]"`, `pip install "jax[cuda12]"`, or the appropriate JAX CUDA extra for your platform.

## Quickstart

We make available all the example studies of the paper. Each case under `Examples/` is a folder with a `config.py` that sets the problem and the reference data `data.npy`. One command runs any of them, from the repository root:

```bash
python -m swaf_pinn --config Examples/1D/Wet_Dam_Break/config.py
```

`config.mode = "train"` trains the network and writes checkpoints to `ckpt/` in the example's folder; then run the same command with `--config.mode=predict` to write the predictions on the reference grid to `predictions.pkl`:

```bash
python -m swaf_pinn --config Examples/1D/Wet_Dam_Break/config.py --config.mode=predict
```

Any config entry can be overridden the same way, for example `--config.seed=2`, and `--workdir` writes the outputs to another folder. Finally, plot the predictions:

```bash
python Evaluation/plotter.py Examples/1D/Wet_Dam_Break
```

The same can be done from Python, for example in a notebook:

```python
import importlib.util
from swaf_pinn import train_and_evaluate, evaluate

spec = importlib.util.spec_from_file_location("config", "Examples/1D/Wet_Dam_Break/config.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
config = module.get_config()

train_and_evaluate(config, "Examples/1D/Wet_Dam_Break")   # trains; writes ckpt/
evaluate(config, "Examples/1D/Wet_Dam_Break")             # writes predictions.pkl
```

The second argument is the folder that holds `data.npy` and receives `ckpt/` and `predictions.pkl`.

In any config file (see any `Examples/*/*/config.py` for concrete values), you will find the following sections:

- `physics`: the bed elevation `bed_fn` and its analytic slope, and the Manning coefficient `manning_n`.
- `arch`: the network `depth` and `width`.
- `training`: the number of iterations `max_steps`, the number of residual points per iteration `num_residual_points`, and optionally `num_time_windows` for long simulations.
- `logging`: how often to print and save the losses and relative L2 errors, and to save checkpoints (`-1`: never; the last checkpoint is always saved).

See **[CONFIG_GUIDELINE.md](CONFIG_GUIDELINE.md)** for every config entry: type, required or optional, default, and the rule it must satisfy. A wrong config (wrong type, negative value, missing bed slope, ...) is reported all at once by `swaf_pinn.utils.validate_config`, before any model is built.

### What `data.npy` is used for

Each example folder holds one data file, `data.npy`, with the reference solution on a space-time grid. The library reads it for three purposes:

| Use | What is read | When |
|---|---|---|
| **Domain** | the first and last values of `t`, `x` (and `y`) | before training: the space-time box where collocation points are drawn, and the position of the boundaries |
| **Initial condition** | `h` (or `hb`), `u` (and `v`) at the first time level `t[0]` | in the initial-condition loss, at every iteration; with time windows, only for the first window, each later window starting from the prediction of the previous one |
| **Reference solution** | `h`, `u` (and `v`) at all time levels | only to measure the error: the relative L2 errors printed during training and in the final summary, and the reference fields stored next to the predictions in `predictions.pkl` |

The reference solution at later times never enters the loss: the training uses only the equations, the initial condition and the boundary conditions. The boundary conditions are not read from `data.npy`; they are fixed by the problem type, outflow (zero gradient) at both ends in 1D and reflecting walls on the four sides in 2D, imposed at the boundary positions of the grid.

## How it works

### Trial space

The network takes `(x, t)` in 1D or `(x, y, t)` in 2D, embeds it with fixed random Fourier features (scale `σ = 2`), and passes it through a `tanh` multilayer perceptron. Its outputs are

| | 1D | 2D |
|---|---|---|
| state | `w`, `u` | `w`, `u`, `v` |
| auxiliary flux | `hu`, `hu² + gh²/2` | `hu² + gh²/2`, `hv² + gh²/2`, `hu`, `hv`, `huv` |

and the water depth is recovered as `h = softplus(w - b)`.

### Loss

The loss is the weighted sum of

- the **PDE residuals** of the mass and momentum equations, in strong form, where the divergence acts on the predicted flux;
- the **flux-consistency residuals**, the difference between the predicted flux and the analytic flux of `(h, u, v)`;
- the **initial and boundary conditions**: outflow (zero gradient) in 1D and walls in 2D.

All residuals are evaluated at `training.num_residual_points` collocation points (20 000 in every example), drawn uniformly at random in the space-time box of the data grid (extended in time by two grid steps past the last time). A new set is drawn at every iteration; no point is reused, and there is no fixed training set. With several GPUs, each draws its own `num_residual_points` points. The initial condition is imposed on the grid points of `data.npy` at `t[0]`, and the boundary conditions on the grid points of each boundary at all grid times. Derivatives are computed in forward mode: the network is linearized once at each point (`jax.linearize`), then differentiated along `t`, `x` (and `y`). The loss weights start at 100 for the initial condition and 1 otherwise, and are updated every 1000 steps by gradient-norm balancing with momentum 0.9.

### Optimization

SOAP, with its preconditioner updated every 10 steps, a linear learning-rate warm-up from 0 to `1e-3` over 5000 steps, then multiplication by 0.9 every 2000 steps (the same schedule in every example), with gradient clipping to a global norm of 1. Long simulations (the laboratory example) split the time axis into `training.num_time_windows` windows, each initialized from the prediction of the previous one at its final time.

> **Warning — always use `float64`.** `swaf_pinn` sets `jax_enable_x64` on import. Double precision improves the training accuracy and stability; single precision brings no gain in time and lower precisions lose accuracy (see [Floating-point precision](#floating-point-precision)).

## Using your own example

To run a new case, you need:

1. **A reference data file `data.npy`** in the example folder: a pickled dictionary with the grids `t`, `x` (and `y` in 2D), the water depth `h` (or the free surface `hb = h + b`), and the velocities `u` (and `v`), each field of shape `(n_t, n_x)` or `(n_t, n_x, n_y)`. The grid sets the domain, the first time level is the initial condition, and all levels are the reference solution used only to report errors (see [What `data.npy` is used for](#what-datanpy-is-used-for)). Without a known solution, fill the later time levels with the initial condition: training is unchanged, and only the reported errors are meaningless. Whether the example is 1D or 2D is inferred from the presence of `y`.
2. **A `config.py`**, adapted from an existing example, with the bed `physics.bed_fn` and its analytic slope (`physics.bed_fn_slope` in 1D, `bed_fn_slope_x`/`bed_fn_slope_y` in 2D), `physics.manning_n` if there is friction, and the training budget.
The easiest path is to copy an existing `Examples/*/*` folder, replace its `data.npy` and `config.py`, and run `python -m swaf_pinn --config <folder>/config.py`.

## Data & checkpoints

Each example's reference data (`data.npy`, and `data_gauges.npy` with the laboratory measurements of the triangular sill) ships with this repository; thus, every case under `Examples/` is runnable out of the box. The reference solutions are exact where available (Examples 4.1, 4.2, 4.7, 4.8) and otherwise computed with the well-balanced positivity-preserving finite-volume scheme of [Karjoun et al.](https://doi.org/10.1016/j.advwatres.2026.105344).

The **trained checkpoints** (`ckpt/`) and **predictions** (`predictions.pkl`) of the best of five seeds for every example are hosted on Zenodo, to keep the code base lightweight: [doi.org/10.5281/zenodo.25452923](https://doi.org/10.5281/zenodo.25452923). Unzip `SWAF-PINN_data.zip` at the root of this repository, which places every file in its example folder, then run an example with `--config.mode=predict` to reproduce the figures and the metrics below without retraining.

## Numerical results

SWAF-PINN predictions of the free surface $w = h + b$ (blue) over the bed (brown) for the ten examples of the paper, in the same order. Two-dimensional examples are shown on a cross-section along $x$; Example 4.7 adds a panel with $w - w_0$, as its waves are too small to see at full scale.

<table>
  <tr>
    <td align="center" width="50%"><img src="assets/figures/gifs/example_4_1.gif" alt="Example 4.1: Wet dam-break flow over flat topography" width="100%"><br><b>Example 4.1</b>: Wet dam-break flow over flat topography</td>
    <td align="center" width="50%"><img src="assets/figures/gifs/example_4_2.gif" alt="Example 4.2: Dry dam-break flow over flat topography" width="100%"><br><b>Example 4.2</b>: Dry dam-break flow over flat topography</td>
  </tr>
  <tr>
    <td align="center" width="50%"><img src="assets/figures/gifs/example_4_3.gif" alt="Example 4.3: Wet dam-break flow over variable bottom topography" width="100%"><br><b>Example 4.3</b>: Wet dam-break flow over variable bottom topography</td>
    <td align="center" width="50%"><img src="assets/figures/gifs/example_4_4.gif" alt="Example 4.4: Small perturbation of a steady state" width="100%"><br><b>Example 4.4</b>: Small perturbation of a steady state</td>
  </tr>
  <tr>
    <td align="center" width="50%"><img src="assets/figures/gifs/example_4_5.gif" alt="Example 4.5: Dry dam-break flow over variable topography with friction" width="100%"><br><b>Example 4.5</b>: Dry dam-break flow over variable topography with friction</td>
    <td align="center" width="50%"><img src="assets/figures/gifs/example_4_6.gif" alt="Example 4.6: Circular dam-break problem" width="100%"><br><b>Example 4.6</b>: Circular dam-break problem</td>
  </tr>
  <tr>
    <td align="center" width="50%"><img src="assets/figures/gifs/example_4_7.gif" alt="Example 4.7: Well-balanced property of the lake at rest" width="100%"><br><b>Example 4.7</b>: Well-balanced property of the lake at rest</td>
    <td align="center" width="50%"><img src="assets/figures/gifs/example_4_8.gif" alt="Example 4.8: Oscillatory flow in a parabolic bowl" width="100%"><br><b>Example 4.8</b>: Oscillatory flow in a parabolic bowl</td>
  </tr>
  <tr>
    <td align="center" width="50%"><img src="assets/figures/gifs/example_4_9.gif" alt="Example 4.9: Dam-break flow over a frictional exponential hump (wet and dry)" width="100%"><br><b>Example 4.9</b>: Dam-break flow over a frictional exponential hump (wet and dry)</td>
    <td align="center" width="50%"><img src="assets/figures/gifs/example_4_10.gif" alt="Example 4.10: Laboratory dam-break over a triangular bottom sill" width="100%"><br><b>Example 4.10</b>: Laboratory dam-break over a triangular bottom sill</td>
  </tr>
</table>

## Results

Relative L² errors (%) on the reference grid, mean ± standard deviation over five seeds (one run for Example 4.10, which is also validated against laboratory gauges; its reference `hv` is zero), and training time of the released code on one NVIDIA H100 GPU (mean ± standard deviation over five seeds):

| Example | Problem | `w` (or `h`) | `hu` | `hv` | Time (min) |
|---|---|---|---|---|---|
| 4.1 | Wet dam-break | 0.43 ± 0.06 | (`u`) 2.43 ± 0.35 | – | 5.1 ± 0.1 |
| 4.2 | Dry dam-break | 0.35 ± 0.02 | 2.14 ± 0.22 | – | 19.1 ± 0.2 |
| 4.3 | Wet dam-break over topography | 1.147 ± 0.003 | 12.07 ± 0.04 | – | 9.7 ± 0.1 |
| 4.4 | Small perturbation of a steady state | 0.169 ± 0.006 | 6.13 ± 0.23 | – | 19.2 ± 0.1 |
| 4.5 | Dry dam-break with friction and topography | 0.429 ± 0.006 | 3.59 ± 0.04 | – | 9.8 ± 0.1 |
| 4.6 | Circular dam-break | 1.58 ± 0.04 | 6.30 ± 0.11 | 6.29 ± 0.15 | 7.9 ± 0.1 |
| 4.7 | Lake at rest | (4.2 ± 0.4)·10⁻³ | RMS 1.3·10⁻⁶ | RMS 0.8·10⁻⁶ | 27.3 ± 0.4 |
| 4.8 | Oscillating flow in a parabolic bowl | 0.0102 ± 0.0006 | 0.54 ± 0.03 | 0.48 ± 0.03 | 50.8 ± 1.0 |
| 4.9 | Frictional hump, wet | 0.75 ± 0.02 | 3.87 ± 0.13 | 14.45 ± 0.18 | 8.3 ± 0.1 |
| 4.9 | Frictional hump, dry | 0.54 ± 0.02 | 1.38 ± 0.02 | 4.40 ± 0.05 | 40.8 ± 0.6 |
| 4.10 | Laboratory dam-break over a triangular sill | 7.17 | 13.54 | – | 416 ± 4 |

On the wet dam-break, SWAF-PINN is more accurate than the PINN of [Tian et al.](https://doi.org/10.1029/2025WR040052) (0.87%) and the well-balanced finite-volume scheme of [Karjoun et al.](https://doi.org/10.1016/j.advwatres.2026.105344) on the same grid (0.65%), at a higher computational cost.

<p align="center">
  <b>Wet dam-break: water depth and discharge</b><br><br>
  <img src="assets/figures/wet_dam_break.png" alt="Wet dam-break: predicted and exact water depth and discharge at three times" width="80%">
</p>

<p align="center">
  <b>Auxiliary flux against a standard PINN (wet dam-break)</b><br><br>
  <img src="assets/figures/auxiliary_flux_vs_standard.png" alt="Training loss, water-depth error and final profile of the auxiliary-flux and standard PINN" width="95%">
</p>

<p align="center">
  <b>Circular dam-break</b><br><br>
  <img src="assets/figures/circular_dam_break.png" alt="Circular dam-break: predicted and reference free surface at three times" width="90%">
</p>

<p align="center">
  <b>Lake at rest over a Gaussian bump</b><br><br>
  <img src="assets/figures/lake_at_rest.png" alt="Lake at rest: predicted and exact free surface at three times" width="90%">
</p>

<p align="center">
  <b>Oscillating flow in a parabolic bowl</b><br><br>
  <img src="assets/figures/parabolic_bowl.png" alt="Parabolic bowl: predicted and exact water body at three times" width="70%">
</p>

<p align="center">
  <b>Dry dam-break over a frictional exponential hump</b><br><br>
  <img src="assets/figures/exponential_hump_dry.png" alt="Dry dam-break over a hump: predicted and reference water depth" width="90%">
</p>

<p align="center">
  <b>Laboratory dam-break over a triangular sill: setup and gauge measurements</b><br><br>
  <img src="assets/figures/laboratory_setup.png" alt="Laboratory flume with the triangular sill and the three gauges" width="60%"><br>
  <img src="assets/figures/laboratory_gauges.png" alt="Measured and predicted water level at the three gauges" width="95%">
</p>

## Computational cost

Training cost in double precision (FP64) on one NVIDIA H100 SXM5 GPU (80 GB), with 8 CPU cores and 64 GB of RAM per run (mean ± standard deviation over five seeds). The time excludes the loading of the data and the evaluation of the errors.

| Example | Iterations | ms/iteration | Total (min) | Peak memory (GiB) |
|---|---|---|---|---|
| 4.1 | 50 000 | 6.1 | 5.1 ± 0.1 | 2.09 |
| 4.2 | 200 000 | 5.7 | 19.1 ± 0.2 | 2.09 |
| 4.3 | 100 000 | 5.8 | 9.7 ± 0.1 | 2.08 |
| 4.4 | 200 000 | 5.7 | 19.2 ± 0.1 | 2.09 |
| 4.5 | 100 000 | 5.9 | 9.8 ± 0.1 | 2.08 |
| 4.6 | 50 000 | 9.5 | 7.9 ± 0.1 | 4.05 |
| 4.7 | 200 000 | 8.2 | 27.3 ± 0.4 | 4.05 |
| 4.8 | 400 000 | 7.6 | 50.8 ± 1.0 | 4.32 |
| 4.9 (wet) | 50 000 | 9.9 | 8.3 ± 0.1 | 4.05 |
| 4.9 (dry) | 200 000 | 12.2 | 40.8 ± 0.6 | 5.10 |
| 4.10 | 10 × 300 000 | 8.3 | 416 ± 4 | 4.06 |

One iteration costs about 6 ms in 1D and between 7.6 and 12.2 ms in 2D, where the network has twice as many outputs and residuals; the bed slope and the Manning friction add to the cost of every residual evaluation. The peak GPU memory does not exceed 5.1 GiB, a small part of the 80 GB available.

## Floating-point precision

Cost and relative L² errors (%) of every example trained in three precisions, with the same network, optimizer, loss and hyperparameters (mean ± standard deviation over five seeds; three for Examples 4.8 and 4.9 dry). FP64: double precision (default); FP32: single precision; TF32: single precision in which the matrix products of the network run on the tensor cores of the H100 (11 bits of mantissa).

| Example | Precision | ms/iteration | Peak memory (GiB) | `w` (or `h`) | `hu` | `hv` |
|---|---|---|---|---|---|---|
| 4.1 | FP64 | 6.06 | 2.09 | 0.452 ± 0.115 | 2.44 ± 0.67 | – |
|     | FP32 | 6.49 | 1.01 | 0.436 ± 0.075 | 2.35 ± 0.43 | – |
|     | TF32 | 4.91 | 0.77 | 0.472 ± 0.077 | 2.53 ± 0.44 | – |
| 4.2 | FP64 | 5.62 | 2.09 | 0.378 ± 0.012 | 2.39 ± 0.24 | – |
|     | FP32 | 6.14 | 1.01 | 0.359 ± 0.031 | 2.32 ± 0.24 | – |
|     | TF32 | 4.29 | 0.77 | 0.466 ± 0.018 | 3.06 ± 0.13 | – |
| 4.3 | FP64 | 5.81 | 2.08 | 1.153 ± 0.014 | 12.12 ± 0.14 | – |
|     | FP32 | 6.21 | 1.01 | 1.154 ± 0.012 | 12.13 ± 0.12 | – |
|     | TF32 | 4.46 | 0.77 | 1.104 ± 0.010 | 11.46 ± 0.08 | – |
| 4.4 | FP64 | 5.64 | 2.09 | 0.161 ± 0.004 | 5.82 ± 0.16 | – |
|     | FP32 | 6.10 | 1.01 | 0.164 ± 0.008 | 5.95 ± 0.28 | – |
|     | TF32 | 4.17 | 0.77 | 0.179 ± 0.011 | 6.20 ± 0.37 | – |
| 4.5 | FP64 | 5.77 | 2.08 | 0.427 ± 0.008 | 3.62 ± 0.03 | – |
|     | FP32 | 6.26 | 1.01 | 0.424 ± 0.006 | 3.60 ± 0.05 | – |
|     | TF32 | 4.43 | 0.77 | 0.456 ± 0.014 | 4.17 ± 0.10 | – |
| 4.6 | FP64 | 9.40 | 4.05 | 1.626 ± 0.085 | 6.37 ± 0.20 | 6.31 ± 0.17 |
|     | FP32 | 10.52 | 2.03 | 1.598 ± 0.076 | 6.48 ± 0.30 | 6.47 ± 0.30 |
|     | TF32 | 7.07 | 1.41 | 1.333 ± 0.035 | 5.70 ± 0.13 | 5.67 ± 0.11 |
| 4.7 | FP64 | 8.07 | 4.05 | 0.0042 ± 0.0004 | – | – |
|     | FP32 | 9.09 | 2.03 | 0.0044 ± 0.0005 | – | – |
|     | TF32 | 5.77 | 1.45 | 0.0152 ± 0.0008 | – | – |
| 4.8 | FP64 | 7.75 | 4.32 | 0.011 | 0.57 ± 0.02 | 0.51 ± 0.02 |
|     | FP32 | 8.20 | 2.10 | 0.010 | 0.55 ± 0.02 | 0.48 ± 0.02 |
|     | TF32 | 5.36 | 1.69 | 0.016 ± 0.001 | 0.85 ± 0.03 | 0.75 ± 0.04 |
| 4.9 (wet) | FP64 | 9.79 | 4.05 | 0.755 ± 0.019 | 3.89 ± 0.12 | 14.59 ± 0.10 |
|     | FP32 | 10.73 | 2.03 | 0.733 ± 0.025 | 3.76 ± 0.15 | 14.30 ± 0.23 |
|     | TF32 | 7.42 | 1.70 | 0.713 ± 0.007 | 3.65 ± 0.04 | 14.65 ± 0.26 |
| 4.9 (dry) | FP64 | 12.05 | 5.10 | 0.538 ± 0.008 | 1.38 ± 0.08 | 4.40 ± 0.03 |
|     | FP32 | 12.14 | 3.42 | 0.523 ± 0.006 | 1.40 ± 0.04 | 4.41 ± 0.08 |
|     | TF32 | 7.80 | 2.78 | 0.610 ± 0.011 | 1.67 ± 0.04 | 5.14 ± 0.15 |

FP32 keeps the accuracy of FP64 and halves the memory, but it is 1% to 13% slower, since the network is too small for single precision to pay off without the tensor cores. TF32 is 19% to 35% faster than FP64, but it increases the errors on most examples, by a factor of about 1.5 on the parabolic bowl (4.8) and 3.6 on the lake at rest (4.7). FP64 is the only precision that keeps the accuracy of all examples, which is why it is the default; TF32 remains an option for faster exploratory runs.

## Evaluation and plotting

- `Evaluation/plotter.py` — all result figures of an example from its `predictions.pkl`. It finds out by itself whether the example is 1D or 2D and whether it has a bed:

  ```bash
  python Evaluation/plotter.py Examples/1D/Wet_Dam_Break                    # w and hu at three times
  python Evaluation/plotter.py Examples/2D/Circular_Dam_Break --y 5         # 3D surface and cross-section
  python Evaluation/plotter.py Examples/2D/Dam_Break_exp_hump_Friction --view contours
  ```

  `--view` picks `profiles` (1D), `surface`, `cross` or `contours` (2D); `--times`, `--x`/`--y`, `--filled` and a few more options are listed by `python Evaluation/plotter.py -h`. The text of every figure is scaled to the paper's 10 pt font.

## Repository structure

```
swaf_pinn/                 Core library
  __main__.py               Entry point: python -m swaf_pinn --config <example>/config.py
  network.py                Fourier-feature tanh MLP, train state, SOAP optimizer, adaptive loss weights, training step
  physics.py                Bed and source terms; ShallowWater base (trial space, fields, errors); SWE1D and SWE2D: residuals with the auxiliary flux, losses
  train.py                  Training loop and time windows
  predict.py                Reference data and predictions on the reference grid from a checkpoint
  utils.py                  Sampling, monitoring, checkpoints, config validation, helpers

Examples/                  Per-case study folders, each with its own config.py and data.npy
  1D/Wet_Dam_Break/                        Example 4.1, exact (Stoker) solution
  1D/Dry_Dam_Break/                        Example 4.2, exact (Ritter) solution
  1D/Wet_Dam_Break_Topography/             Example 4.3
  1D/Lake_perturbation/                    Example 4.4
  1D/Dry_Dam_Break_Friction_Topography/    Example 4.5
  2D/Circular_Dam_Break/                   Example 4.6
  2D/Small_perturb_Well_balanced/          Example 4.7, lake at rest
  2D/Flow_parabolic_bowl/                  Example 4.8, exact (Thacker) solution
  2D/Dam_Break_exp_hump_Friction/          Example 4.9, wet case
  2D/Dam_Break_exp_hump_Friction_dry/      Example 4.9, dry case
  2D/Dam_Break_Triangular/                 Example 4.10, laboratory experiment

Evaluation/                Plotting
  plotter.py                All result figures of an example

tests/                     Smoke test run by CI
assets/figures/            Figures used in this README
pyproject.toml             Package metadata and dependencies (pip install -e .)
```

## Contributing

Interested in extending SWAF-PINN (operator learning, coupled physics, ...)? See **[CONTRIBUTING.md](CONTRIBUTING.md)** for known limitations, potential improvements and collaborations, and how to submit a pull request.

## Citation

A full citation of the paper entry will be added here once it is published.

```
@article{kamil_swafpinn,
  title   = {Auxiliary-Flux Physics-Informed Neural Networks for Shallow Water Flows with Variable Topography, Bed Friction, and Wet/Dry Fronts},
  author  = {Kamil, Hamza and Karjoun, Hasan and Mestari, Mohammed},
  journal = {TBD},
  year    = {TBD}
}
```

## License

MIT — see [LICENSE](LICENSE).

## Release info

- **Developer:** Hamza Kamil
- **Version:** 1.0.0
- **First release date:** 20-12-2026
- **JAX version:** 0.9.1 (see `pyproject.toml`)
