import ml_collections
import jax.numpy as jnp

def get_config():
    config = ml_collections.ConfigDict()

    # ============================================================
    # Mode
    # ============================================================
    config.mode = "train"

    # Verbosity: 0 silent, 1 loss and error tables (default), 2 also device and JIT messages.
    config.verbosity = 1

    # ============================================================
    # Reproducibility
    # ============================================================
    config.seed = 4

    # ============================================================
    # Physics
    # ============================================================
    config.physics = physics = ml_collections.ConfigDict()

    # Bed elevation z(x): cosine bump on x ∈ [1.4, 1.6]
    #   b(x) = 0.25·(cos(10π(x−1.5)) + 1)
    physics.bed_fn = lambda x: jnp.where(
        (x > 1.4) & (x < 1.6),
        0.25 * (jnp.cos(10.0 * jnp.pi * (x - 1.5)) + 1.0),
        0.0,
    )

    # Analytic dz/dx (user-supplied, see swaf_pinn/source_terms.py).
    physics.bed_fn_slope = lambda x: jnp.where(
        (x > 1.4) & (x < 1.6),
        -2.5 * jnp.pi * jnp.sin(10.0 * jnp.pi * (x - 1.5)),
        0.0,
    )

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

    training.max_steps           = 200001
    training.num_residual_points = 20000

    # ============================================================
    # Logging
    # ============================================================
    config.logging = logging = ml_collections.ConfigDict()
    logging.log_every_steps = 5000            # print all losses and relative L2 errors; -1: never
    logging.save_loss_every_steps = -1        # save them to logs/; -1: never
    logging.save_model_every_steps = -1       # checkpoint; -1: only at the last iteration

    return config