import argparse
from datetime import datetime
from io import StringIO
from pathlib import Path
from time import perf_counter as now

import numpy as np
import pandas as pd
import yaml
from joblib import Parallel, delayed, parallel_config
from sklearn.linear_model import Lasso
from threadpoolctl import threadpool_limits

from .baselines import guo_ddl, lasso_cv, noise_variance, nonconvex_cv
from .dgp import generate, preprocess, trial_rng
from .early_stopping import (METHODS, ORACLE, SURE, RIC, FOLD, GLOBAL,
                             SpectralSure, cross_validate, design_pair, stopping_index)
from .ir_solvers import dual_gd_ir, hadamard, implicit_lava_ir, lava_parameters
from .metrics import evaluate, summarize
from .spectral import Spectrum, balance


def trial(cfg, scenario, rep):
    rng = trial_rng(cfg["seed"], scenario, rep)
    sample = generate(scenario, rng, **cfg["dgp"])
    X, y, scale = preprocess(sample.X, sample.y, sample.standardize)
    opts = cfg["solver"]
    rows = []
    arrays = {"truth": sample.beta, "scale": scale}

    def record(method, rule, elapsed, diverged=False, **values):
        rows.append(dict(scenario=scenario, rep_id=rep, method=method,
                         stopping_rule=rule, runtime_sec=elapsed,
                         diverged=int(diverged), **values))

    start = now()
    coef, lam = lasso_cv(X, y)
    record("Naive-Lasso", "5-fold CV", now()-start, selected_lambda=lam,
           **evaluate(coef/scale, sample))
    start = now()
    spectrum = Spectrum(X)
    Q = spectrum.transform("trim_median")
    A, w = balance(Q.apply(X))
    b = Q.apply(y)
    arrays["trim_w"] = w
    coef, trim_lambda = lasso_cv(A, b)
    init = coef/w
    elapsed = now()-start
    variance = noise_variance(Q, X, y, init)
    trim_lasso_init_sec = now()-start
    log_p_over_n = np.log(X.shape[1]) / len(y)
    trim_tau = np.sqrt(variance * log_p_over_n)

    def record_trim(method, rule, seconds, lam, gamma):
        record(method, rule, seconds, selected_lambda=lam, sigma2=variance, tau_univ=trim_tau,
               **evaluate(gamma/w/scale, sample, universal=np.abs(gamma) >= trim_tau))

    record_trim("Trim-Lasso", GLOBAL, elapsed, trim_lambda, coef)
    start = now()
    ddl = guo_ddl(X, y, init, variance, scale[0])
    err = ddl["beta1_est"] - sample.beta[0]
    record("Guo-DDL", "DDL", trim_lasso_init_sec + (now()-start), beta1_err=err, sigma2=variance,
           ddl_ci_covered=int(abs(err) <= ddl["ddl_ci_length"]/2), **ddl)

    full = {}
    ridge, lava_w = lava_parameters(X, rng)
    arrays["lava_w"] = lava_w
    for m, (kind, cb) in METHODS.items():
        if kind:
            filt = spectrum.transform(kind, ridge if m == "Implicit-Lava-IR" else None)
            full[m] = filt.apply(X), filt.apply(y)
    grid = None
    if cfg["fold_lasso"]:
        grid = np.geomspace(1., .001, 100) * np.max(np.abs(A.T @ b))/len(y)
    start = now()
    cv, losses, cv_limits, cv_failures, lasso_time = cross_validate(sample, full, opts, rng, grid)
    cv_time = now()-start
    if grid is not None:
        start = now()
        lam = grid[losses.argmin()]
        coef = Lasso(alpha=lam, fit_intercept=False, max_iter=10000).fit(A, b).coef_
        record_trim("Trim-Lasso", FOLD, now()-start+lasso_time, lam, coef)
    for penalty in ("SCAD", "MCP"):
        start = now()
        coef, lam = nonconvex_cv(A, b, penalty)
        record_trim("Trim-"+penalty, GLOBAL, now()-start, lam, coef)

    methods = list(METHODS)
    if cfg.get("run_dual_gd", False):
        methods.extend(["Dual-GD-IR", "Dual-GD-IR-CB"])
    for m in methods:
        start = now()
        observer = None
        sigma2 = variance
        if m.startswith("Dual"):
            path = dual_gd_ir(X, y, rng, normalize=m.endswith("CB"), scale=scale, **opts)
        elif m == "Naive-IR":
            Z, w0 = balance(X)
            path = hadamard(Z, y, scale=scale*w0, **opts)
        else:
            kind, cb = METHODS[m]
            TX, Ty = full[m]
            if m == "Implicit-Lava-IR":
                Z, weight = TX / lava_w, lava_w
            else:
                Z, _, weight = design_pair(TX, Ty, cb)
            filt = spectrum.transform(kind, ridge if m == "Implicit-Lava-IR" else None)
            observer = SpectralSure(filt, Z, opts["eta"], alpha=opts["alpha"],
                                    **cfg.get("spectral_sure", {}))
            if m == "Implicit-Lava-IR":
                path = implicit_lava_ir(X, y, lambda2=ridge, weights=weight, scale=scale,
                                        observer=observer, **opts)
            else:
                path = hadamard(Z, Ty, scale=scale*weight, observer=observer, **opts)
            sigma2 = noise_variance(filt, X, y, init)
            residual = Ty - (path.beta * scale) @ TX.T
            sure = observer.scores(path.t, residual, sigma2)
            ric = observer.scores_ric(path.t, residual, sigma2, X.shape[1])
            arrays[m+"_sure"] = sure
            arrays[m+"_df"] = np.asarray(observer.df)[::opts["eval_every"]]
        tau = np.sqrt(sigma2 * log_p_over_n)
        elapsed = now()-start
        errors = np.linalg.norm(path.beta - sample.beta, axis=1)
        oracle = errors.argmin()
        scores = {ORACLE: errors, **cv.get(m, {})}
        if observer:
            scores[SURE] = sure
            scores[RIC] = ric
        arrays[m+"_t"] = path.t
        arrays[m+"_beta"] = path.beta
        for rule, score in scores.items():
            i = stopping_index(rule, score[:len(path.t)])
            abs_g = np.abs(path.gamma[i])
            values = evaluate(path.beta[i], sample, abs_g >= 5*opts["alpha"],
                              abs_g >= trim_lambda, abs_g >= tau)
            record(m, rule, elapsed, path.diverged, selected_T=path.t[i], oracle_T=path.t[oracle],
                   regret_l2=errors[i]-errors[oracle], cg_limits=path.cg_limits, lambda2=path.lambda2,
                   sigma2=sigma2, tau_univ=tau, df_warning=int(observer.warning) if observer else None,
                   **values)
            arrays[m+"_"+rule] = score[:len(path.t)]
    for row in rows:
        row.update(trim_lasso_init_sec=trim_lasso_init_sec, cv_runtime_sec=cv_time,
                   cv_cg_limits=cv_limits, cv_diverged=cv_failures)
    return pd.DataFrame(rows), arrays


def checkpoint(cfg, folder, scenario, rep):
    dest = folder / "trajectories" / f"{scenario}_{rep:03d}.npz"
    with threadpool_limits(1):
        frame, arrays = trial(cfg, scenario, rep)
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, records=frame.to_csv(index=False), **arrays)
    tmp.replace(dest)
    return dest.name


def run(cfg, folder, resume=False, figures=True):
    start = now()
    snapshot = folder / "config_snapshot.yaml"
    if resume:
        if yaml.safe_load(snapshot.read_text(encoding="utf8")) != cfg:
            raise ValueError("Resume configuration mismatch")
    else:
        folder.mkdir(parents=True, exist_ok=False)
        snapshot.write_text(yaml.safe_dump(cfg), encoding="utf8")
    dest = folder / "trajectories"
    dest.mkdir(exist_ok=True)
    jobs = [(s, r) for r in range(cfg["B"]) for s in cfg["scenarios"]]
    files = [dest / f"{s}_{r:03d}.npz" for s, r in jobs]
    with (folder / "run.log").open("a", encoding="utf8") as log:
        def report(msg):
            line = f"{now()-start:.2f}s {msg}"
            print(line, flush=True)
            print(line, file=log, flush=True)

        report(f"{cfg['mode']} {len(jobs)} trials")
        with parallel_config(backend="loky", inner_max_num_threads=1):
            results = Parallel(n_jobs=cfg["n_jobs"], return_as="generator")(
                delayed(checkpoint)(cfg, folder, s, r)
                for (s, r), f in zip(jobs, files) if not f.exists())
            for name in results:
                report(name)
        frames = []
        for f in files:
            with np.load(f) as data:
                frames.append(pd.read_csv(StringIO(str(data["records"])), float_precision="round_trip"))
        raw = pd.concat(frames, ignore_index=True)
        raw["ddl_unreachable"] = raw["ddl_unreachable"].astype(float)
        raw.to_csv(folder / "raw_trials.csv", index=False)
        summarize(raw).to_csv(folder / "summary_metrics.csv", index=False)
        for col in ("diverged", "df_warning", "cg_limits", "cv_cg_limits", "cv_diverged",
                    "ddl_unreachable"):
            if raw[col].max() > 0:
                report(f"WARNING: {col} max={raw[col].max()}")
        if figures:
            from .plotting import plot_all
            plot_all(folder, raw)
        report(f"Finished {folder}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["smoke", "full"])
    parser.add_argument("--config", type=Path)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    config = args.config or Path("configs") / f"{args.mode or 'smoke'}.yaml"
    cfg = yaml.safe_load(config.read_text(encoding="utf8"))
    if args.mode and args.mode != cfg["mode"]:
        parser.error("--mode conflicts with config")
    folder = args.resume or Path("outputs") / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run(cfg, folder, resume=args.resume is not None)


if __name__ == "__main__":
    main()
