# Config guideline

Every entry a `config.py` (see any `Examples/*/*/config.py`) can set, grouped by
section, with its type, whether it is required, its default if optional, and
the rule it must satisfy. Any other section or key is reported as an error, which
catches misspelled names.

All of this is checked by `swaf_pinn.utils.validate_config`, which runs first --
before any model is built -- in `swaf_pinn.train.train_and_evaluate` and
`swaf_pinn.predict.evaluate`. A config with several mistakes gets one error listing
every one of them, not just the first, e.g.:

```
Invalid config: 3 problem(s) found before training started:
  - config.seed: must be a non-negative integer, got 1.5.
  - config.arch.width: must be a positive integer, got '128'.
  - config.training.max_steps: must be a positive integer, got -3.
```

Dimensionality (1D vs 2D) is not a config flag -- it is inferred from the
reference data: `data.npy` with a `y` grid is a 2D example. The fixed numerical
choices of the method (network outputs, softplus depth, auxiliary flux, Fourier
scale 2, SOAP with warm-up, gradient clipping, initial loss weights, double
precision) are not config entries either; they are described in the README.

---

## Top level

| Key | Type | Required | Default | Rule / choices |
|---|---|---|---|---|
| `mode` | string | yes | -- | `"train"` trains and saves checkpoints in `ckpt/`; `"predict"` restores them and writes `predictions.pkl`. Read by `python -m swaf_pinn`; override it with `--config.mode=predict`. |
| `verbosity` | int | no | `1` | `0` silent, `1` loss and error tables every `logging.log_every_steps` iterations (and time-window messages), `2` also device and JIT messages. |
| `seed` | int | yes | -- | `>= 0`. Seeds the network initialization and the collocation sampling. The examples use the seed of the best of five runs reported in the paper. |

## `physics`

| Key | Type | Required | Default | Rule / choices |
|---|---|---|---|---|
| `bed_fn` | function | no | flat bed (`b = 0`) | Bed elevation `b(x)` in 1D or `b(x, y)` in 2D, written with `jax.numpy`. |
| `bed_fn_slope` | function | yes in 1D if `bed_fn` is set | -- | Analytic `db/dx`. The slope is never obtained by automatic differentiation; hence, it must match `bed_fn`. |
| `bed_fn_slope_x`, `bed_fn_slope_y` | functions | yes in 2D if `bed_fn` is set | -- | Analytic `db/dx` and `db/dy`. |
| `manning_n` | number | no | no friction | `>= 0`. Manning coefficient; friction is on when it is set. |

## `arch`

| Key | Type | Required | Default | Rule / choices |
|---|---|---|---|---|
| `depth` | int | yes | -- | `> 0`. Number of hidden tanh layers (the examples use 6). |
| `width` | int | yes | -- | `> 0`. Neurons per hidden layer, also the number of Fourier features (the examples use 128). |

The network is always the same: random Fourier features (scale 2, frozen) followed
by a `tanh` multilayer perceptron. These two entries are the only ones `arch`
accepts; any other key is reported as an error.

## `training`

| Key | Type | Required | Default | Rule / choices |
|---|---|---|---|---|
| `max_steps` | int | yes | -- | `> 0`. Training iterations, per time window. |
| `num_residual_points` | int | yes | -- | `> 0`. Residual (collocation) points drawn at every iteration (the examples use 20000). |
| `num_time_windows` | int | no | `1` | `> 0`. Splits the time axis into equal windows trained in turn; each window starts from the prediction of the previous one at its final time. Used for the laboratory example. |
| `resume` | bool | no | `False` | Continue each window from its latest checkpoint in `ckpt/`. |

## `logging`

| Key | Type | Required | Default | Rule / choices |
|---|---|---|---|---|
| `log_every_steps` | int | yes | -- | `> 0` or `-1`. Iterations between two printed tables of all loss terms and the relative L2 errors of `w`, `hu` (and `hv`) on the full reference grid. `-1` prints nothing. |
| `save_loss_every_steps` | int | yes | -- | `> 0` or `-1`. Iterations between two records of the same values in `logs/_loss_log.pkl` (one file per time window). `-1` saves nothing. Each record evaluates the errors on the full reference grid, which adds a few percent to the training time when records are frequent. |
| `save_model_every_steps` | int | yes | -- | `> 0` or `-1`. Iterations between two checkpoints of the full training state (network parameters, optimizer state, loss weights), saved as `ckpt/checkpoint_<iteration>` (`ckpt/time_window_<k>/checkpoint_<iteration>` with time windows). Every checkpoint is kept; for example, `10000` with `max_steps = 50001` keeps `checkpoint_10000`, ..., `checkpoint_50000` and `checkpoint_50001`. The last iteration of each window is always saved, which keeps every run ready for evaluation; `-1` saves only that last checkpoint. Evaluation and `training.resume` use the latest one. |

The relative L2 error of a field is skipped when its reference is zero (e.g. `hv` in Example 4.10).

## `problem` and `data` (optional)

| Key | Type | Required | Default | Rule / choices |
|---|---|---|---|---|
| `problem.dim` | int | no | inferred | `1` or `2`. Normally inferred from `data.npy`. |
| `data.path` | string | no | `<example folder>/data.npy` | Path to an existing reference data file, if it is not in the example folder. |
