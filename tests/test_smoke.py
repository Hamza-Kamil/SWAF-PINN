"""
End-to-end smoke test: train a tiny network for a few steps on one 1D and one 2D
example, then evaluate the checkpoint.

This is NOT an accuracy test. It catches the breaks that matter most for a research
repository: an install that succeeds but a run that crashes or produces NaNs, after a
dependency update, a refactor, or an API change in JAX, Flax or Optax. It reuses the
examples' real config.py and data.npy, so it follows the code path users run, with a
tiny network and a few steps, and it writes only into a pytest tmp_path.
"""
import importlib.util
import pickle
import shutil
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent


def _config(example):
    spec = importlib.util.spec_from_file_location("config", REPO_ROOT / "Examples" / example / "config.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cfg = module.get_config()
    cfg.verbosity = 0
    cfg.arch.depth = 2
    cfg.arch.width = 16
    cfg.training.max_steps = 3
    cfg.training.num_residual_points = 64
    cfg.logging.log_every_steps = 1
    cfg.logging.save_loss_every_steps = 1
    cfg.logging.save_model_every_steps = 2
    return cfg


@pytest.mark.parametrize("example", ["1D/Wet_Dam_Break", "2D/Circular_Dam_Break"])
def test_short_training_and_evaluation(example, tmp_path):
    import swaf_pinn.train as train
    import swaf_pinn.predict as predict

    shutil.copy(REPO_ROOT / "Examples" / example / "data.npy", tmp_path / "data.npy")
    cfg = _config(example)
    cfg.mode = "train"
    train.train_and_evaluate(cfg, str(tmp_path))

    cfg = _config(example)
    cfg.mode = "predict"
    predict.evaluate(cfg, str(tmp_path))

    assert (tmp_path / "logs" / "_loss_log.pkl").is_file(), "the loss history was not saved"
    saved = sorted(p.name for p in (tmp_path / "ckpt").iterdir())
    assert saved == ["checkpoint_2", "checkpoint_3"], f"every checkpoint must be kept, got {saved}"
    with open(tmp_path / "predictions.pkl", "rb") as f:
        predictions = pickle.load(f)
    for key in ("h_pred", "u_pred"):
        assert np.all(np.isfinite(predictions[key])), f"{key} has NaN or inf values"
        assert predictions[key].shape == predictions[key.replace("pred", "ref")].shape
    assert np.all(predictions["h_pred"] >= 0), "the softplus depth must be non-negative"


def test_invalid_config_is_reported():
    from swaf_pinn.utils import validate_config

    cfg = _config("1D/Wet_Dam_Break")
    cfg.training.max_steps = -1
    cfg.logging.log_every_steps = 0
    cfg.logging.log_evry_steps = 100
    with pytest.raises(ValueError, match="3 problem") as error:
        validate_config(cfg)
    for name in ("max_steps", "log_every_steps", "log_evry_steps"):
        assert name in str(error.value)
