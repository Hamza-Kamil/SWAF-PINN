"""Generic helpers: printing, errors, checkpoints, files, config checks."""

import inspect, os, pickle
from functools import partial
import jax, jax.numpy as jnp, numpy as np, optax
from flax import serialization
from flax.training import checkpoints
from jax import pmap, random
from jax.tree_util import tree_map
from tabulate import tabulate


def patch_optax_for_soap():
    """Add the dtype argument soap_jax needs to optax 0.2.4's tree_zeros_like."""
    tree_zeros_like = optax.tree_utils.tree_zeros_like
    if "dtype" in inspect.signature(tree_zeros_like).parameters:
        return

    def tree_zeros_like_with_dtype(tree, dtype=None):
        zeros = tree_zeros_like(tree)
        return zeros if dtype is None else tree_map(lambda x: x.astype(dtype) if hasattr(x, "astype") else x, zeros)

    optax.tree_utils.tree_zeros_like = tree_zeros_like_with_dtype


def vprint(config, level, *args):
    """Print if config.verbosity >= level."""
    if getattr(config, "verbosity", 1) >= level:
        print(*args, flush=True)


def banner(title, rows, width=64):
    """Title rule and key/value rows."""
    pad = width - len(title) - 2
    lines = ["─" * (pad // 2) + f" {title} " + "─" * (pad - pad // 2)]
    return "\n".join(lines + [f"  {key:<16} {value}" for key, value in rows])


def print_summary(config, model, seconds, norms, num_windows):
    """Model, training budget, training time, peak GPU memory and relative L2 errors over all windows."""
    params = first_device(model.state).params
    steps = config.training.max_steps
    rows = [("model", f"{type(model).__name__}, {config.arch.depth} x {config.arch.width} tanh with Fourier "
                      f"features, {model.out_dim} outputs, {sum(x.size for x in jax.tree_util.tree_leaves(params))} parameters"),
            ("training", f"{num_windows} x {steps} iterations, {config.training.num_residual_points} residual points, SOAP"),
            ("time", f"{seconds / 60:.1f} min ({1000 * seconds / (steps * num_windows):.2f} ms/iteration)")]
    peaks = [(d.memory_stats() or {}).get("peak_bytes_in_use") for d in jax.local_devices()]
    if all(p is not None for p in peaks):
        rows.append(("peak memory", f"{max(peaks) / 1024 ** 3:.2f} GiB per device"))
    for name, (error, reference) in zip(("w", "hu", "hv"), np.asarray(norms)):
        value = f"{100 * np.sqrt(error / reference):.3f} %" if reference > 1e-6 else "reference is zero"
        rows.append((f"rel. L2 {name}", value))
    print(banner("Summary", rows), flush=True)


def split_into_windows(n_total, num_windows):
    """Time levels per window; the remainder goes to the last."""
    steps = [n_total // num_windows] * num_windows
    steps[-1] += n_total % num_windows
    return steps


@partial(pmap, in_axes=(0, None), static_broadcasted_argnums=(2,))
def uniform_points(key, domain, num_residual_points):
    """Uniform points in the box domain (rows [min, max]), one batch per device."""
    return random.uniform(key, (num_residual_points, domain.shape[0]), minval=domain[:, 0], maxval=domain[:, 1])


def monitor(config, model, state, batch, references):
    """All loss terms and the relative L2 errors (%) of the fields with a non-zero reference."""
    log = {f"{k}_loss": v for k, v in model.losses(state.params, state, batch).items()}
    for name, (error, reference) in zip(model.field_names, model.error_norms(state.params, *references)):
        if reference > 1e-6:
            log[f"{name}_l2_error"] = 100.0 * jnp.sqrt(error / reference)
    return log


def print_table(step, seconds, log):
    """Loss/error table of one step."""
    rows = [[k, f"{v:.3f} %" if k.endswith("_l2_error") else f"{v:.3e}"] for k, v in log.items()]
    table = tabulate(rows, headers=[f"Iter: {step:3d}", f"Time: {seconds:.3f}"], tablefmt="simple",
                     disable_numparse=True)
    print("-" * (len(table.split("\n")[0]) + 2) + "\n" + table, flush=True)


def first_device(tree):
    """First-device copy of a replicated pytree, on the host."""
    return jax.device_get(tree_map(lambda x: x[0], tree))


def save_checkpoint(state, ckpt_dir, keep_all=False):
    """Save a replicated state as ckpt_dir/checkpoint_<step>; keep every one, or only the latest."""
    os.makedirs(ckpt_dir, exist_ok=True)
    if jax.process_index() == 0:
        state = first_device(state)
        checkpoints.save_checkpoint(ckpt_dir, state, step=int(state.step), keep=2 ** 31 if keep_all else 1,
                                    overwrite=True)


def checkpoint_dir(workdir, window, num_windows):
    """ckpt/, or ckpt/time_window_<k>/ with several time windows."""
    return os.path.join(workdir, "ckpt", *([f"time_window_{window + 1}"] if num_windows > 1 else []))


def resume_checkpoint(state, ckpt_dir):
    """Replicated state and step of the latest checkpoint in ckpt_dir, or (state, 0) if none."""
    if checkpoints.latest_checkpoint(ckpt_dir) is None:
        return state, 0
    restored = checkpoints.restore_checkpoint(ckpt_dir, target=first_device(state))
    return jax.device_put_replicated(restored, jax.local_devices()), int(restored.step)


def restore_checkpoint(state, ckpt_dir):
    """Load params, step and loss weights of the latest checkpoint into state."""
    restored = checkpoints.restore_checkpoint(ckpt_dir=ckpt_dir, target=None)
    if restored is None:
        raise FileNotFoundError(f"No checkpoint found in {ckpt_dir}.")
    current = serialization.to_state_dict(state)
    for key in ("params", "step", "loss_weights"):
        if key in restored:
            current[key] = restored[key]
    return serialization.from_state_dict(state, current)


def append_record(path, record):
    """Append a record to a pickle history file (float64 saved as float32)."""
    def compact(value):
        array = np.asarray(value)
        if array.dtype != np.float64:
            return value
        array = array.astype(np.float32)
        return array.item() if array.ndim == 0 else array

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "ab") as f:
        pickle.dump({key: compact(value) for key, value in record.items()}, f)


def load_data_file(config, workdir):
    """Dictionary in config.data.path, else <workdir>/data.npy."""
    path = getattr(getattr(config, "data", None), "path", None) or os.path.join(workdir or "", "data.npy")
    if not os.path.exists(path):
        raise FileNotFoundError(f"No reference data at {path}: add data.npy to the example folder "
                                "or set config.data.path.")
    return np.load(path, allow_pickle=True).item()


KNOWN_KEYS = {
    None: {"mode", "verbosity", "seed", "physics", "arch", "training", "logging", "problem", "data"},
    "physics": {"bed_fn", "bed_fn_slope", "bed_fn_slope_x", "bed_fn_slope_y", "manning_n"},
    "arch": {"depth", "width"},
    "training": {"max_steps", "num_residual_points", "num_time_windows", "resume"},
    "logging": {"log_every_steps", "save_loss_every_steps", "save_model_every_steps"},
    "problem": {"dim"},
    "data": {"path"},
}


def validate_config(config):
    """Report all config problems at once (see CONFIG_GUIDELINE.md)."""
    problems = []

    def get(section, key, default=None):
        sec = config if section is None else getattr(config, section, None)
        return default if sec is None else getattr(sec, key, default)

    def check(section, key, rule, message, required=False):
        name = key if section is None else f"{section}.{key}"
        value = get(section, key)
        if value is None:
            if required:
                problems.append(f"config.{name}: required, but not set.")
            return
        try:
            ok = rule(value)
        except Exception:
            ok = False
        if not ok:
            problems.append(f"config.{name}: {message}, got {value!r}.")

    is_int = lambda v: isinstance(v, int) and not isinstance(v, bool)
    is_number = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)
    positive_int = lambda v: is_int(v) and v > 0
    every = lambda v: is_int(v) and (v > 0 or v == -1)

    for section, allowed in KNOWN_KEYS.items():
        sec = config if section is None else getattr(config, section, None)
        if sec is None or not hasattr(sec, "keys"):
            continue
        prefix = "config." if section is None else f"config.{section}."
        for key in sorted(set(sec.keys()) - allowed):
            problems.append(f"{prefix}{key}: not an option; {'sections and keys' if section is None else 'allowed'} "
                            f"are {', '.join(sorted(allowed))}.")

    check(None, "mode", lambda v: v in ("train", "predict"), 'must be "train" or "predict"', required=True)
    check(None, "verbosity", lambda v: is_int(v) and 0 <= v <= 2, "must be 0, 1 or 2")
    check(None, "seed", lambda v: is_int(v) and v >= 0, "must be a non-negative integer", required=True)

    check("arch", "depth", positive_int, "must be a positive integer", required=True)
    check("arch", "width", positive_int, "must be a positive integer", required=True)

    check("training", "max_steps", positive_int, "must be a positive integer", required=True)
    check("training", "num_residual_points", positive_int, "must be a positive integer", required=True)
    check("training", "num_time_windows", positive_int, "must be a positive integer")
    check("training", "resume", lambda v: isinstance(v, bool), "must be True or False")

    for key in ("log_every_steps", "save_loss_every_steps", "save_model_every_steps"):
        check("logging", key, every, "must be a positive integer, or -1 for never", required=True)

    check("physics", "manning_n", lambda v: is_number(v) and v >= 0, "must be a non-negative number")
    for key in ("bed_fn", "bed_fn_slope", "bed_fn_slope_x", "bed_fn_slope_y"):
        check("physics", key, callable, "must be a function")
    if callable(get("physics", "bed_fn")):
        dim = get("problem", "dim")
        slopes = {1: ["bed_fn_slope"], 2: ["bed_fn_slope_x", "bed_fn_slope_y"]}.get(
            dim, ["bed_fn_slope"] if get("physics", "bed_fn_slope_x") is None else ["bed_fn_slope_x", "bed_fn_slope_y"])
        for key in slopes:
            if not callable(get("physics", key)):
                problems.append(f"config.physics.{key}: physics.bed_fn is set, hence its analytic slope "
                                f"physics.{key} must be set too.")

    check("problem", "dim", lambda v: v in (1, 2), "must be 1 or 2")
    check("data", "path", lambda v: isinstance(v, str) and os.path.isfile(v), "must be the path of an existing file")

    if problems:
        raise ValueError(f"Invalid config: {len(problems)} problem(s) found before training started:\n  - "
                         + "\n  - ".join(problems))
