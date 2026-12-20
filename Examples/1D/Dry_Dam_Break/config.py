import ml_collections

def get_config():
    config = ml_collections.ConfigDict()

    # ============================================================
    # Mode
    # ============================================================
    config.mode = "train"  # "train" or "predict"

    # ============================================================
    # Reproducibility
    # ============================================================
    config.seed = 1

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

    training.max_steps = 200001
    training.num_residual_points = 20000

    # ============================================================
    # Logging
    # ============================================================
    config.logging = logging = ml_collections.ConfigDict()
    logging.log_every_steps = 5000            # print all losses and relative L2 errors; -1: never
    logging.save_loss_every_steps = -1        # save them to logs/; -1: never
    logging.save_model_every_steps = 100001   # checkpoint; -1: only at the last iteration

    return config