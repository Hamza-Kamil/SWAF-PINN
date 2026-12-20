import ml_collections
import numpy as np
import jax.numpy as jnp

def get_config():
    config = ml_collections.ConfigDict()

    # ============================================================
    # Mode
    # ============================================================
    config.mode = "train"  # "train" or "predict"

    # Verbosity: 0 silent, 1 loss and error tables (default), 2 also device and JIT messages.
    config.verbosity = 1

    # ============================================================
    # Reproducibility
    # ============================================================
    config.seed = 3

    # ============================================================
    # Physics
    # ============================================================
    config.physics = physics = ml_collections.ConfigDict()

    # Bed elevation z(x): pass a function, or None/"flat" for no topography
    physics.bed_fn = lambda x: 0.5 * jnp.cos(2.0 * jnp.pi * x) ** 2

    # Analytic dz/dx (user-supplied, see swaf_pinn/source_terms.py).
    physics.bed_fn_slope = lambda x: -jnp.pi * jnp.sin(4.0 * jnp.pi * x)

    # Manning friction
    physics.manning_n    = np.sqrt(10 / 9.812)  

    # ============================================================
    # Architecture
    # ============================================================

    config.arch = arch = ml_collections.ConfigDict()

    arch.depth = 6
    arch.width = 128

    # ============================================================
    # Training
    # ============================================================
    config.training = training = ml_collections.ConfigDict()

    training.max_steps = 100001
    training.num_residual_points = 20000

    # ============================================================
    # Logging
    # ============================================================
    config.logging = logging = ml_collections.ConfigDict()
    logging.log_every_steps = 5000            # print all losses and relative L2 errors; -1: never
    logging.save_loss_every_steps = -1        # save them to logs/; -1: never
    logging.save_model_every_steps = -1       # checkpoint; -1: only at the last iteration

    return config