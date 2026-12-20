import ml_collections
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

    # Manning coefficient
    physics.manning_n = 0.1

    physics.bed_fn = lambda x, y: 0.5* jnp.exp(-0.5*(x-5)**2-(y-2.5)**2)

    # Analytic dz/dx, dz/dy (user-supplied, see swaf_pinn/source_terms.py).
    physics.bed_fn_slope_x = lambda x, y: -0.5 * (x - 5) * jnp.exp(-0.5*(x-5)**2-(y-2.5)**2)
    physics.bed_fn_slope_y = lambda x, y: -(y - 2.5) * jnp.exp(-0.5*(x-5)**2-(y-2.5)**2)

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

    training.max_steps = 50001
    training.num_residual_points = 20000

    # ============================================================
    # Logging
    # ============================================================
    config.logging = logging = ml_collections.ConfigDict()
    logging.log_every_steps = 2000            # print all losses and relative L2 errors; -1: never
    logging.save_loss_every_steps = -1        # save them to logs/; -1: never
    logging.save_model_every_steps = -1       # checkpoint; -1: only at the last iteration

    return config