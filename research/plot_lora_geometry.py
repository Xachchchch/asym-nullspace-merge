"""Generate vector figures from the archived weight-space measurements."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, NullLocator, PercentFormatter


BLUE = "#205a86"
ORANGE = "#b74623"
INK = "#1b2836"
FAMILIES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def save_energy(rows, destination):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharex=True, sharey=True, layout="constrained")
    for ax, (role, label, color) in zip(
        axes, [("math", "Math protected (rank 1)", BLUE), ("classifier", "Classifier protected (rank 16)", ORANGE)]
    ):
        selected = [row for row in rows if row["primary"] == role and row["mode"] == "two-sided"]
        for index, family in enumerate(FAMILIES):
            values = sorted(
                float(row["retained_energy"]) for row in selected if row["module"].endswith("." + family)
            )
            jitter = 0.14 * np.sin(2.4 * np.arange(len(values)))
            ax.scatter(values, index + jitter, s=9, alpha=0.58, color=color, linewidths=0, zorder=2)
            ax.plot(np.median(values), index, marker="|", color=INK, ms=12, mew=1.6, zorder=3)
        ax.set(title=label, xlim=(0.50, 1.013), xticks=[0.50, 0.60, 0.70, 0.80, 0.90, 1.0])
        ax.set(yticks=range(len(FAMILIES)), yticklabels=[name.replace("_proj", "") for name in FAMILIES])
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="x", color="#dee5ea")
    axes[0].invert_yaxis()
    axes[0].set_ylabel("Module family")
    fig.supxlabel("Secondary update energy retained")
    fig.savefig(destination / "energy_retention.pdf")
    plt.close(fig)


def save_reparameterization(summary, destination):
    fig, ax = plt.subplots(figsize=(6.9, 2.8), layout="constrained")
    ranks = [1, 2, 4, 8, 16]
    x = np.arange(len(ranks))
    stats = [summary[str(k)] for k in ranks]
    quartiles = np.array([entry["factor_q1_median_q3"] for entry in stats])
    ax.errorbar(
        x, quartiles[:, 1],
        yerr=[quartiles[:, 1] - quartiles[:, 0], quartiles[:, 2] - quartiles[:, 1]],
        color=BLUE, fmt="o", ms=5, capsize=4, lw=1.3, zorder=4,
    )
    ax.scatter(x + 0.12, [entry["factor_max"] for entry in stats], marker="x", s=35, color=BLUE, zorder=5)
    ax.scatter(x + 0.23, [entry["delta_max"] for entry in stats], marker="D", s=22, color=ORANGE, zorder=5)
    ax.set(
        ylabel="Relative update change",
        xlabel="Protected rank $k$",
        xticks=x + 0.08,
        xticklabels=ranks,
        xlim=(-0.34, 4.64),
        yscale="log",
        ylim=(2e-16, 2),
    )
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=7))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.grid(axis="y", color="#dee5ea")
    ax.legend(
        handles=[
            Line2D([], [], marker="o", ls="", color=BLUE, label="Factor SVD, median and IQR"),
            Line2D([], [], marker="x", ls="", color=BLUE, label="Factor SVD, maximum"),
            Line2D([], [], marker="D", ls="", color=ORANGE, label="Update SVD, maximum"),
        ],
        loc="center left", bbox_to_anchor=(0.04, 0.53), frameon=True,
        facecolor="white", edgecolor="#dee5ea",
    )
    fig.savefig(destination / "factor_sensitivity.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parent
    parser.add_argument("--data", type=Path, default=root / "paper_data")
    parser.add_argument("--output", type=Path, default=root.parent / "output/pdf/asym_nsp_figures")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
        "axes.labelcolor": INK, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#91a1ae", "xtick.color": INK, "ytick.color": INK,
        "pdf.fonttype": 42,
    })
    with (args.data / "projection_metrics.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    summary = json.loads((args.data / "summary.json").read_text(encoding="utf-8"))
    save_energy(rows, args.output)
    save_reparameterization(summary["reparameterization"], args.output)


if __name__ == "__main__":
    main()
