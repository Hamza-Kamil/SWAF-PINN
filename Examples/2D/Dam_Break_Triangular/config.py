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
    config.seed = 1999

    # ============================================================
    # Physics
    # ============================================================
    config.physics = physics = ml_collections.ConfigDict()

    # Manning coefficient
    physics.manning_n = 0.011

    def _triangular_bed(x, y):
        height = 0.065
        half_width = 0.45
        x_peak = 4.45
        x0 = x_peak - half_width
        x2 = x_peak + half_width
        slope = height / half_width
        z_flat = 0.0
        z_rise = slope * (x - x0)
        z_fall = -slope * (x - x2)
        return jnp.where(
            x <= x0,
            z_flat,
            jnp.where(x <= x_peak, z_rise, jnp.where(x <= x2, z_fall, z_flat)),
        )

    physics.bed_fn = _triangular_bed

    # Analytic dz/dx, dz/dy (user-supplied, see swaf_pinn/source_terms.py).
    # Piecewise-constant slope of the piecewise-linear bed above; dz/dy = 0.
    def _triangular_bed_slope_x(x, y):
        height = 0.065
        half_width = 0.45
        x_peak = 4.45
        x0 = x_peak - half_width
        x2 = x_peak + half_width
        slope = height / half_width
        return jnp.where(
            x <= x0,
            0.0,
            jnp.where(x <= x_peak, slope, jnp.where(x <= x2, -slope, 0.0)),
        )

    def _triangular_bed_slope_y(x, y):
        return jnp.zeros_like(x)

    physics.bed_fn_slope_x = _triangular_bed_slope_x
    physics.bed_fn_slope_y = _triangular_bed_slope_y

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

    training.max_steps = 300001
    training.num_residual_points = 20000
    training.num_time_windows = 10

    # ============================================================
    # Logging
    # ============================================================
    config.logging = logging = ml_collections.ConfigDict()
    logging.log_every_steps = 10000           # print all losses and relative L2 errors; -1: never
    logging.save_loss_every_steps = -1        # save them to logs/; -1: never
    logging.save_model_every_steps = 100000   # checkpoint; -1: only at the last iteration

    return config