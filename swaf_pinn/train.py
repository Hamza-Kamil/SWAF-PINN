"""Training loop of SWAF-PINN."""

import os, time
import jax, jax.numpy as jnp
from jax import random
from swaf_pinn.physics import SWE1D, SWE2D
from swaf_pinn.predict import load_reference
from swaf_pinn.utils import (append_record, checkpoint_dir, first_device, monitor, print_summary, print_table,
                             resume_checkpoint, save_checkpoint, split_into_windows, uniform_points, validate_config,
                             vprint)


def train_window(config, workdir, model, next_batch, references, window):
    """Train one time window."""
    logs = config.logging
    log_every, save_every, model_every = logs.log_every_steps, logs.save_loss_every_steps, logs.save_model_every_steps
    name = "_loss_log.pkl" if getattr(config.training, "num_time_windows", 1) == 1 else \
        f"time_window_{window + 1}_loss_log.pkl"
    history = os.path.join(workdir, "logs", name)
    max_steps = config.training.max_steps

    ckpt = checkpoint_dir(workdir, window, getattr(config.training, "num_time_windows", 1))
    first = 0
    if getattr(config.training, "resume", False):
        model.state, first = resume_checkpoint(model.state, ckpt)
        vprint(config, 1, f"resume: window {window + 1} from step {first}")
    for step in range(first, max_steps):
        start = time.time()
        batch = next_batch()
        model.state = model.step(model.state, batch)
        if step % 1000 == 0:
            model.state = model.update_weights(model.state, batch)

        show = getattr(config, "verbosity", 1) > 0 and log_every > 0 and step % log_every == 0
        save = save_every > 0 and step % save_every == 0
        if jax.process_index() == 0 and (show or save):
            jax.block_until_ready(model.state)
            seconds = time.time() - start
            log = monitor(config, model, first_device(model.state), first_device(batch), references)
            if show:
                print_table(step, seconds, log)
            if save:
                append_record(history, {"step": step, **log})

        if (model_every > 0 and (step + 1) % model_every == 0) or step + 1 == max_steps:
            save_checkpoint(model.state, ckpt, keep_all=model_every > 0)


def train_and_evaluate(config, workdir):
    """Train window by window; each starts from the previous prediction one step past its end."""
    workdir = os.path.abspath(workdir)
    t_star, coords, references = load_reference(config, workdir)
    validate_config(config)
    Model = SWE1D if len(coords) == 1 else SWE2D
    key = random.PRNGKey(config.seed)

    def draw(domain):
        nonlocal key
        key, subkey = random.split(key)
        return uniform_points(random.split(subkey, jax.local_device_count()), domain,
                              config.training.num_residual_points)

    initial, start = tuple(f[0] for f in references), 0
    seconds, norms = 0.0, 0.0
    windows = split_into_windows(len(t_star), getattr(config.training, "num_time_windows", 1))
    for window, steps in enumerate(windows):
        if len(windows) > 1:
            vprint(config, 1, f"Training time window {window + 1}")
        t = t_star[:steps] - t_star[0]
        domain = jnp.array([[t[0], t[-1] + 2 * (t[1] - t[0])]] + [[c[0], c[-1]] for c in coords])

        model = Model(config, initial, t, *coords)
        window_refs = tuple(f[start:start + steps] for f in references)
        begin = time.time()
        train_window(config, workdir, model, lambda: draw(domain), window_refs, window)
        jax.block_until_ready(model.state)
        seconds += time.time() - begin
        norms = norms + model.error_norms(first_device(model.state).params, *window_refs)

        if window < len(windows) - 1:
            initial = model.fields_at(first_device(model.state).params, t[-1] + (t[1] - t[0]))
        start += steps
    print_summary(config, model, seconds, norms, len(windows))
