"""Train or evaluate an example: python -m swaf_pinn --config Examples/1D/Wet_Dam_Break/config.py"""
import os

import jax
from absl import app, flags
from ml_collections import config_flags

import swaf_pinn.predict as predict
import swaf_pinn.train as train
from swaf_pinn.utils import vprint

jax.config.update("jax_default_matmul_precision", "highest")

FLAGS = flags.FLAGS
config_flags.DEFINE_config_file("config", None, "Path to the example's config.py.", lock_config=True)
flags.DEFINE_string("workdir", None, "Folder with data.npy; checkpoints and predictions are written here "
                    "(default: the folder of config.py).")
flags.mark_flag_as_required("config")


def main(argv):
    config = FLAGS.config
    vprint(config, 2, f"Devices: {jax.devices()}")
    path = config_flags.get_config_filename(FLAGS["config"])
    workdir = os.path.abspath(FLAGS.workdir or os.path.dirname(os.path.abspath(path)))
    if config.mode == "train":
        train.train_and_evaluate(config, workdir)
    elif config.mode == "predict":
        predict.evaluate(config, workdir)
    else:
        raise ValueError(f'config.mode must be "train" or "predict", not {config.mode!r}')


if __name__ == "__main__":
    app.run(main)
