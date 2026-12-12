import numpy as np
import pandas as pd


def support(mask, truth):
    tp = np.count_nonzero(mask & truth)
    size = int(mask.sum())
    fp = size - tp
    s = int(truth.sum())
    return dict(tpr=tp/s, fpr=fp/(len(mask)-s), fdr=fp/max(1, size),
                f1=2*tp/(s+size), support_size=size)


def evaluate(beta, sample, mask=None, alternate=None, universal=None):
    diff = beta - sample.beta
    err = np.linalg.norm(diff)
    truth = sample.beta != 0
    result = dict(l2_err=err, rel_l2_err=err/np.linalg.norm(sample.beta),
                  l1_err=np.abs(diff).sum(), causal_risk=diff @ sample.sigma_E @ diff,
                  beta1_est=beta[0], beta1_err=diff[0])
    result.update(support(beta != 0 if mask is None else mask, truth))
    for suffix, selected in (("lambda", alternate), ("univ", universal)):
        if selected is not None:
            result.update({f"{k}_{suffix}": v for k, v in support(selected, truth).items()})
    return result


def summarize(df):
    groups = df.groupby(["scenario", "method", "stopping_rule"])
    cols = list(df.select_dtypes(include=["number", "bool"]).columns.drop("rep_id"))
    stats = groups[cols].agg(["mean", "median", "std"])
    stats.columns = [f"{x}_{'emp_sd' if y == 'std' else y}" for x, y in stats.columns]
    numeric = df[cols].astype(float)
    g = numeric.groupby([df[k] for k in ["scenario", "method", "stopping_rule"]])
    iqr = (g.quantile(.75) - g.quantile(.25)).add_suffix("_iqr")
    out = pd.concat([stats, iqr], axis=1)
    out["beta1_bias"] = out.beta1_err_mean
    out["beta1_rmse"] = groups.beta1_err.agg(lambda x: np.sqrt(np.mean(x**2)))
    out["beta1_emp_sd"] = out.beta1_est_emp_sd
    out["B"] = groups.size()
    return out.reset_index()
