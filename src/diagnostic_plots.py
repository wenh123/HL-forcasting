"""Render both manuscript figures from fold summaries and paired intervals."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def render(root):
    P = root / "figures"
    P.mkdir(exist_ok=True)
    d = pd.read_csv(root / "metrics.csv")
    d = d[d.symbol != "SPY"]
    fig, ax = plt.subplots(1, 2, figsize=(7, 2.75))
    plt.rcParams.update({"pdf.fonttype": 42})
    for a, name, title in zip(ax, ["loss", "half"], ["A   Endpoint error", "B   Width error"]):
        for model, label, c, marker in [
            ("hard", "Hard median", "#075e61", "o"),
            ("historical", "Historical median", "#a44421", "s"),
            ("persistence", "Persistence", "#49568b", "^"),
        ]:
            data = (
                d[(d.model == model) & (d.end.isin([5, 15]) | (d.start == 16))]
                .groupby("start")[name]
                .mean()
            )
            a.plot(
                range(3),
                data * (2 if name == "half" else 1),
                color=c,
                label=label,
                marker=marker,
                ms=5,
                lw=1.6,
            )
        a.set_xticks(range(3), ["1–5", "6–15", "16–30"])
        a.set_title(title, loc="left", weight="bold", fontsize=10)
        a.set_xlabel("Forecast steps", fontsize=9)
        a.set_ylabel("Basis points", fontsize=9)
        a.spines[["top", "right"]].set_visible(False)
        a.tick_params(labelsize=8)
        a.grid(axis="y", alpha=0.24)
    fig.legend(
        *ax[0].get_legend_handles_labels(), ncol=3, loc="lower center", fontsize=9, frameon=False
    )
    fig.tight_layout(rect=[0, 0.09, 1, 1])
    fig.savefig(P / "Figure-2.pdf", bbox_inches="tight")
    plt.close()
    ci = pd.read_csv(root / "intervals.csv").query("block==30")
    fig, axes = plt.subplots(2, 2, figsize=(7, 4.5), sharey=True)
    for a, (key, title) in zip(
        axes.flat,
        [
            ("persistence", "A   Endpoints vs. persistence"),
            ("historical", "B   Endpoints vs. historical median"),
            ("soft", "C   Endpoints vs. soft median"),
            ("historical_width", "D   Width vs. historical median"),
        ],
    ):
        a.axvline(0, c="#7c8a92", ls="--", lw=0.8)
        for y, s in enumerate(["extra", "GLD", "IWM", "QQQ", "SPY"]):
            r = ci[(ci.symbol == s) & (ci.metric == "hard-" + key)].iloc[0]
            a.errorbar(
                r.estimate,
                y,
                xerr=[[r.estimate - r.lo], [r.hi - r.estimate]],
                color=["#1b304c", "#076461", "#076461", "#076461", "#717989"][y],
                capsize=2.5,
                fmt="D" if y == 0 else "o",
                ms=4,
            )
        a.set_yticks(range(5), ["Three funds", "GLD", "IWM", "QQQ", "SPY"])
        a.set_ylim(-0.55, 4.55)
        a.tick_params(length=0, labelsize=8, pad=4)
        a.spines[["top", "left", "right"]].set_visible(False)
        a.set_title(title, fontsize=9, weight="bold", loc="left")
        a.set_xlabel("Difference (bp)", fontsize=8)
        a.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(P / "Figure-1.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    render(parser.parse_args().root)
