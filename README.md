# confounding_ir_sim

Simulation study of implicit regularization for high-dimensional linear regression with hidden confounding. Compares spectral trimming, column balancing, and Lava against sparse regression baselines across seven scenarios.

## Run

From the repository root, use Python 3.10+ in a virtual environment:

```sh
python -m pip install -r requirements.txt
python -m pytest -v
python -m src.runner --config configs/smoke.yaml
```

| Configuration | n | p | Repetitions per scenario | Steps |
|---|---:|---:|---:|---:|
| [Smoke](configs/smoke.yaml) | 120 | 200 | 5 | 1500 |
| [Full](configs/full.yaml) | 300 | 500 | 100 | 4000 |

Run the full simulation with `python -m src.runner --mode full`. Set `n_jobs` in the YAML file to control parallelism.

Each run writes a configuration snapshot, trial and summary CSVs, trajectory checkpoints, figures, and a log to `outputs/<run_id>/`. Resume with the same configuration and `--resume outputs/<run_id>`.

## Interpretation

Oracle uses the true coefficients. Guo-DDL estimates only the first coordinate. Check the log and trial flags for CG iteration limits, divergence, degrees-of-freedom bounds, and unreachable DDL variance targets. A stop at the final checkpoint may indicate that a longer path is needed.

The implicit Lava solver uses randomized low-rank estimation and warm-started CG. The comparison pipeline also computes a shared spectral basis for diagnostics and other methods.
