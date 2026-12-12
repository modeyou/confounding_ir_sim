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
| [Smoke](configs/smoke.yaml) | 300 | 500 | 5 | 3000 |
| [Full](configs/full.yaml) | 300 | 500 | 200 | 4500 |

Run the full simulation with `python -m src.runner --mode full`. Set `n_jobs` in the YAML file to control parallelism. Set `run_dual_gd: true` to include both experimental Dual-GD variants.

Each run writes a configuration snapshot, trial and summary CSVs, trajectory checkpoints, figures, and a log to `outputs/<run_id>/`. Resume with the same configuration and `--resume outputs/<run_id>`.

## Interpretation

Oracle uses the true coefficients. Guo-DDL estimates only the first coordinate. Check the log and trial flags for CG iteration limits, divergence, degrees-of-freedom bounds, and unreachable DDL variance targets. A stop at the final checkpoint may indicate that a longer path is needed.

IR paths use three-fold CV. The coefficient on degrees of freedom before division by n is `2 * sigma2 * log(p)` for Spectral-RIC and `2 * sigma2` for Spectral-SURE. All rules select the first exact minimum among valid scores. The dot on each RIC curve in Figure 4 marks that checkpoint.

Both configurations screen weights at `max(1e-6, 100 * alpha**2)` each step and accumulate active weights for five steps before updating the residual operator. Intermediate steps reuse the latest degrees of freedom. Smoke and full checkpoints are aligned to these blocks (every 15 and 20 steps respectively). To use the original per-step recursion and cutoff, set `spectral_sure: {df_stride: 1, active_tol: 1.0e-8}`.

Figure 3 shows RIC for spectral IR, with support based on the universal threshold `sqrt(sigma2 * log(p) / n)` applied to the optimization coefficients. The CSV retains the original `5 * alpha` threshold and the `_lambda` comparison alongside `_univ` metrics. Figure 4 compares all six stopping rules.

Both Trim-Lasso variants, Trim-SCAD and Trim-MCP report native support and `_univ` metrics computed on balanced coefficients. For median CB-Trim-IR with RIC, add `trim_lasso_init_sec` to `runtime_sec` once to include the shared spectrum, Trim-Lasso fit and variance estimate. Guo-DDL already includes this cost. SCAD/MCP fitting times exclude shared preprocessing; add the same initialization for comparisons that use the shared variance estimate. The joint CV time is shared across rules.

The implicit Lava solver estimates ridge strength and column weights from the same randomized low-rank decomposition. Warm-started CG uses the original design and at most 60 iterations. The comparison pipeline computes a shared spectral basis separately for diagnostics and other methods.

Guo-DDL searches below the cross-validated nodewise penalty to reach a variance ratio of 1.25. If no crossing is found down to 0.0001 times that penalty, the best observed ratio is reported with `ddl_unreachable` set.
