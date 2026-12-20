# Contributing to SWAF-PINN

Thanks for your interest in extending SWAF-PINN. This page lists the current
limitations of the library, a set of concrete directions for contributions or
collaborations, and how to send a pull request.

---

## Current limitations

- **One solution per run.** Each trained network solves one problem: one bed,
  one friction coefficient, one initial condition. A new scenario needs a new
  training run; there is no generalization across scenarios.
- **Higher cost than classical solvers.** Training takes from minutes (1D) to
  about 7 hours (the laboratory example) on one H100 GPU, much more than the
  finite-volume reference scheme on the same problem. The strength of the
  method is its flexibility (no mesh, a solution continuous in space and time), not
  its speed for a single forward run.
- **Well-balancedness is only enforced weakly.** The lake at rest is
  preserved to about `4e-3 %`, through the residual loss, not exactly by
  construction as in well-balanced finite-volume schemes.
- **Long simulations need time windows.** Over long times the training is
  split into windows (`training.num_time_windows`), each started from the
  previous prediction, and errors can accumulate from window to window.

If you run into a limitation not listed here, please open an issue. It helps
prioritize what to document or fix next.

---

## Potential improvements and collaborations

### Operator learning

- Condition the network on the bed, the friction or the initial condition, such
  that one trained model covers a family of scenarios (DeepONet- or neural-operator
  style), for flood-risk studies that need many forward runs.

### Coupled and extended physics

- Couple the surface flow with subsurface flow for rainfall-runoff-infiltration
  problems, and add rainfall source terms.
- Vegetation drag and contaminant transport.

### Other potential improvements

- **More examples:** further laboratory or field cases with measured data in
  `Examples/`.

---

## How to submit a pull request

1. **Open an issue first** for anything beyond a small fix (typo, doc
   clarification, obvious bug) -- a short discussion up front avoids wasted
   work on approaches that won't be merged.
2. **Fork the repository** and create a branch off `main` named for what it
   does, e.g. `operator-learning` or `fix-time-windows`.
3. **Keep changes focused.** One pull request per concern -- don't mix a
   feature with an unrelated refactor.
4. **Run the checks you have locally** before opening the PR:
   - The package should still install and import: `pip install -e ".[test]"`.
   - `python -m py_compile swaf_pinn/*.py` should pass with no errors.
   - `pytest tests/ -v` should pass (it is also run by CI on every pull request).
   - If you touched `validate_config` in `swaf_pinn/utils.py`, run it on every
     `Examples/*/*/config.py` and confirm each still validates.
5. **Update `CONFIG_GUIDELINE.md`** if you add, remove, or change the default
   of any config entry -- it is the single source of truth for what `config.py`
   accepts.
6. **Write a clear PR description**: what problem it solves, how you tested
   it, and any change of results or config that a user needs to know about.
7. **Open the pull request** against `main` and respond to review feedback --
   most reviews focus on the correctness of the physics and numerics (fluxes,
   source terms, wet/dry treatment) and on keeping 1D and 2D consistent.

Questions before starting on something larger (operator learning,
coupled physics) are welcome as a GitHub issue -- happy to
discuss design direction and collaborations before you invest the time.
