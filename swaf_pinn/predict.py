"""Reference data, and checkpoint predictions saved to predictions.pkl."""

import os, pickle
import jax.numpy as jnp, ml_collections, numpy as np
from swaf_pinn.physics import SWE1D, SWE2D, bed
from swaf_pinn.utils import checkpoint_dir, load_data_file, restore_checkpoint, split_into_windows, validate_config, vprint


def load_reference(config, workdir):
    """t, (x[, y]) and (h, u[, v]) of data.npy; sets config.problem.dim (2 if y exists)."""
    data = load_data_file(config, workdir)
    dim = getattr(getattr(config, "problem", None), "dim", None) or (2 if "y" in data else 1)
    locked = config.is_locked
    config.unlock()
    config.problem = config.get("problem") or ml_collections.ConfigDict()
    config.problem.dim = dim
    if locked:
        config.lock()

    t_star = data["t"].flatten()
    coords = [data[c].flatten() for c in ("x", "y")[:dim]]
    if "h" in data:
        h = np.real(data["h"])
    else:
        h = np.real(data["hb"]) - np.asarray(bed(config, *np.meshgrid(*coords, indexing="ij")))[None]
    return t_star, coords, (h,) + tuple(np.real(data[f]) for f in ("u", "v")[:dim])


def evaluate(config, workdir):
    """Predict every time window from its checkpoint; save predictions.pkl."""
    workdir = os.path.abspath(workdir)
    t_star, coords, references = load_reference(config, workdir)
    validate_config(config)
    Model = SWE1D if len(coords) == 1 else SWE2D
    num_windows = getattr(config.training, "num_time_windows", 1)

    predictions = []
    for window, steps in enumerate(split_into_windows(len(t_star), num_windows)):
        path = checkpoint_dir(workdir, window, num_windows)
        model = Model(config, tuple(f[0] for f in references), t_star[:steps] - t_star[0], *coords)
        try:
            model.state = restore_checkpoint(model.state, path)
        except FileNotFoundError:
            vprint(config, 1, f"No checkpoint in {path}; keeping the {len(predictions)} window(s) before it.")
            break
        predictions.append(model.grid_fields(model.state.params))
    if not predictions:
        raise FileNotFoundError(f'No checkpoint in {workdir}/ckpt: train first (config.mode = "train").')

    n = sum(len(p[0]) for p in predictions)
    names = ["h", "u", "v"][:len(references)]
    fields = {f"{k}_pred": jnp.concatenate([p[i] for p in predictions]) for i, k in enumerate(names)}
    fields.update({f"{k}_ref": f[:n] for k, f in zip(names, references)})
    fields.update({"t": t_star[:n], **dict(zip(("x", "y"), coords))})
    path = os.path.join(workdir, "predictions.pkl")
    with open(path, "wb") as f:
        pickle.dump({k: np.asarray(v) for k, v in fields.items()}, f)
    vprint(config, 1, f"Saved predictions to {path}")
