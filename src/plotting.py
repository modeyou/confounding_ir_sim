import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

from .early_stopping import ORACLE, SURE, RIC, FOLD, GLOBAL, NAIVE, stopping_index
from .dgp import SCENARIOS

COLORS = ["#155d91", "#d65731", "#008570", "#905291", "#ca8a04",
          "#385459", "#728e32", "#c84171", "#5170ce"]
RULES = [ORACLE, RIC, SURE, FOLD, GLOBAL, NAIVE]
CB = "CB-Trim-IR-med"


def save(fig, dest, name):
    for ext in ("png", "pdf"):
        fig.savefig(dest / f"{name}.{ext}", dpi=155, bbox_inches="tight")
    plt.close(fig)


def signals(ax, t, beta):
    for j in range(5):
        ax.plot(t, beta[:, j], color=COLORS[j], label=rf"$\beta_{j+1}$")
    ax.plot(t, np.abs(beta[:, 5:]).max(axis=1), "--", color=".45", label="Max |noise|")


def trajectories(dest, samples):
    methods = ["Naive-IR", "Vanilla-Trim-IR", "CB-Trim-IR-adapt", "Implicit-Lava-IR"]
    fig, axs = plt.subplots(4, 4, figsize=(14, 10), sharex=True, sharey="row")
    for k, data in enumerate(samples[:2]):
        for j, method in enumerate(methods):
            top, bottom = axs[2*k:2*k+2, j]
            t = data[method+"_t"][1:]
            beta = data[method+"_beta"][1:]
            top.semilogx(t, np.linalg.norm(beta-data["truth"], axis=1), color="#283846")
            signals(bottom, t, beta)
            for i, rule in enumerate(RULES):
                key = method+"_"+rule
                if key in data and rule != GLOBAL:
                    stop = data[method+"_t"][stopping_index(rule, data[key])]
                    if stop:
                        top.axvline(stop, color=COLORS[i], linestyle=":", lw=1.6)
            if not k:
                top.set_title(method)
            if j == 0:
                top.set_ylabel(f"S{k+1}   L2 error")
                bottom.set_ylabel("Coefficient")
            if k:
                bottom.set_xlabel("Iteration (log scale)")
    handles = [Line2D([], [], color=COLORS[i], ls=":", label=r)
               for i, r in enumerate(RULES) if r != GLOBAL]
    fig.legend(handles=handles, loc="upper center", ncol=5)
    fig.legend(*axs[1, 0].get_legend_handles_labels(), loc="lower center", ncol=6)
    fig.tight_layout(rect=(0, .035, 1, .965))
    save(fig, dest, "fig1_trajectories_S1_S2")


def spotlight(dest, data):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, m in zip(axes, ("Vanilla-Trim-IR", CB)):
        signals(ax, data[m+"_t"], data[m+"_beta"])
        ax.set(title=m, xlabel="Iteration")
    axes[0].set_ylabel("Coefficient (original scale)")
    fig.suptitle("S3    Strong confounding: 1, 2     /     Weak confounding: 3, 4, 5")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=6)
    fig.tight_layout(rect=(0, .09, 1, 1))
    save(fig, dest, "fig2_S3_column_balance_spotlight")


def boxes(ax, frame, key, labels, metric, ylabel):
    width = .84 / len(labels)
    for j, label in enumerate(labels):
        sub = frame[frame[key] == label]
        values = [sub.loc[sub.scenario == s, metric].dropna() for s in SCENARIOS]
        pos = np.arange(7) + width * (j - (len(labels)-1)/2)
        ax.boxplot(values, positions=pos, widths=.86*width, patch_artist=True,
                   boxprops=dict(facecolor=COLORS[j], lw=.65),
                   medianprops=dict(color="black"), flierprops=dict(markersize=2))
    ax.set_xticks(range(7), [s[:2] for s in SCENARIOS])
    ax.set(xlim=(-.6, 6.6), ylabel=ylabel)
    ax.grid(axis="x", visible=False)


def legend(fig, labels, ncol):
    handles = [Patch(color=COLORS[i], label=m) for i, m in enumerate(labels)]
    fig.legend(handles=handles, loc="upper center", ncol=ncol, frameon=False)


def benchmark(dest, raw):
    methods = ["Naive-Lasso", "Trim-Lasso", "Trim-SCAD", "Trim-MCP", "Vanilla-Trim-IR",
               CB, "CB-Trim-IR-adapt", "CB-Lava-IR", "Implicit-Lava-IR"]
    ir = raw.stopping_rule.eq(RIC)
    baseline = raw.method.isin(methods[:4]) & raw.stopping_rule.isin(["5-fold CV", GLOBAL])
    subset = raw.loc[baseline | ir].copy()
    for metric in ["f1", "fdr"]:
        subset.loc[ir, metric] = raw.loc[ir, metric+"_univ"]
    fig, axes = plt.subplots(4, 1, figsize=(14, 10))
    for ax, metric in zip(axes, ["l2_err", "l1_err", "f1", "fdr"]):
        boxes(ax, subset, "method", methods, metric, metric)
    legend(fig, methods, 5)
    axes[0].set_title("IR: Spectral-RIC stopping and universal threshold for F1 / FDR")
    fig.tight_layout(rect=(0, 0, 1, .93))
    save(fig, dest, "fig3_methods_benchmark_S1_to_S7")


def stopping(dest, raw, samples):
    fig = plt.figure(figsize=(15, 9))
    grid = fig.add_gridspec(3, 7)
    for i, metric in enumerate(["l2_err", "regret_l2"]):
        boxes(fig.add_subplot(grid[i, :]), raw[raw.method == CB], "stopping_rule",
              RULES, metric, CB+"   "+metric)
    legend(fig, RULES, 6)
    for j, data in enumerate(samples):
        ax = fig.add_subplot(grid[2, j])
        t = data[CB+"_t"]
        ax.plot(t, data[CB+"_"+ORACLE], color=COLORS[0])
        ax.tick_params(axis="y", labelcolor=COLORS[0])
        ax.set(title=f"S{j+1}", xlabel="Iteration")
        right = ax.twinx()
        ric = data[CB+"_"+RIC]
        right.plot(t, ric, color=COLORS[1], ls="--", marker="o",
                   markevery=[stopping_index(RIC, ric)], markersize=5)
        right.tick_params(axis="y", labelcolor=COLORS[1])
        if j == 0:
            ax.set_ylabel("L2 error", color=COLORS[0])
        if j == 6:
            right.set_ylabel(RIC, color=COLORS[1])
    fig.tight_layout(rect=(0, 0, 1, .955))
    save(fig, dest, "fig4_early_stopping_comparison")


def plot_all(folder, raw):
    dest = folder/"figures"
    dest.mkdir(exist_ok=True)
    samples = []
    for s in SCENARIOS:
        with np.load(folder/"trajectories"/f"{s}_000.npz") as z:
            samples.append(dict(z))
    with plt.rc_context({"axes.spines.top": False, "axes.grid": True,
                         "grid.alpha": .18, "font.size": 9}):
        trajectories(dest, samples)
        spotlight(dest, samples[2])
        benchmark(dest, raw)
        stopping(dest, raw, samples)
