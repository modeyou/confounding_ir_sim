from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.dgp import SCENARIOS, generate, trial_rng
from src.runner import run


def test_scenarios():
    for s in SCENARIOS:
        sample = generate(s, trial_rng(18, s, 1))
        np.testing.assert_array_equal(sample.X, generate(s, trial_rng(18, s, 1)).X)
        assert sample.standardize == (s == SCENARIOS[2])
        assert sample.gamma.shape == ({"S5": 15, "S7": 0}.get(s[:2], 3), 500)
        if s.startswith("S6"):
            assert np.all(sample.gamma[:, :2] != 0)
            assert np.all((sample.gamma != 0).sum(axis=1) == 50)


def test_serial_parallel_and_resume(tmp_path):
    cfg = yaml.safe_load((Path(__file__).parents[1]/"configs/smoke.yaml").read_text())
    cfg.update(B=1, scenarios=list(SCENARIOS[:2]), n_jobs=1)
    cfg["dgp"].update(n=50, p=70)
    cfg["solver"].update(steps=40)
    serial, parallel = tmp_path/"one", tmp_path/"two"
    run(cfg, serial, figures=False)
    cfg["n_jobs"] = 2
    run(cfg, parallel, figures=False)
    def numerical(folder):
        raw = pd.read_csv(folder/"raw_trials.csv", float_precision="round_trip")
        assert (raw.trim_lasso_init_sec > 0).all()
        assert raw.groupby(["scenario", "rep_id"]).trim_lasso_init_sec.nunique().eq(1).all()
        trim = raw[raw.method.isin(["Trim-Lasso", "Trim-SCAD", "Trim-MCP"])]
        assert len(trim) == 4 * len(cfg["scenarios"])
        assert trim[["f1_univ", "fdr_univ"]].notna().all().all()
        assert (trim.support_size_univ <= trim.support_size).all()
        np.testing.assert_allclose(trim.tau_univ, np.sqrt(trim.sigma2 * np.log(70) / 50))
        return raw.drop(columns=["runtime_sec", "cv_runtime_sec", "trim_lasso_init_sec"])
    pd.testing.assert_frame_equal(numerical(serial), numerical(parallel), check_exact=True)
    before = (parallel/"raw_trials.csv").read_bytes()
    run(cfg, parallel, resume=True, figures=False)
    assert before == (parallel/"raw_trials.csv").read_bytes()
    summary = pd.read_csv(parallel/"summary_metrics.csv")
    ddl = summary[summary.method == "Guo-DDL"]
    assert ddl.ddl_unreachable_mean.isin([0., 1.]).all()
    assert ddl.l2_err_mean.isna().all()
