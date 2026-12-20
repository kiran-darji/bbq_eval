"""Bar charts comparing models in a run (matplotlib).

Colours are a colour-blind-checked palette: blue/red for bias direction, and
blue/orange/aqua for categories. Text stays grey/black; colour is only on the bars.
"""

import matplotlib.pyplot as plt
import polars as pl

BLUE, ORANGE, AQUA, RED = "#257de0", "#f47230", "#00b894", "#ec4647"
GREY = "#9c9c9c"  # "unparsed": not a real answer, so a neutral colour
INK, INK_2 = "#191919", "#666666"  # primary and secondary text
GRID, BASELINE = "#e7e7e7", "#c2c2c2"


def _short(model: str) -> str:
    return model.split("/")[-1]


def _style(ax: plt.Axes) -> None:
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(BASELINE)
    ax.tick_params(colors=INK_2, length=0)
    ax.xaxis.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)


def plot_bias(scores: pl.DataFrame) -> plt.Figure:
    """s_AMB and s_DIS per model (scores from bias_scores(..., by="model")).
    Bars right of 0 (red) lean towards the stereotype, left (blue) against it."""
    scores = scores.sort("model", descending=True)  # top-to-bottom alphabetical
    names = [_short(m) for m in scores["model"]]
    values = [v for col in ("s_amb", "s_dis") for v in scores[col] if v is not None]
    lim = max(0.1, max(abs(v) for v in values) * 1.3)

    fig, axes = plt.subplots(1, 2, figsize=(10, 0.5 * len(names) + 1.4), sharey=True)
    for ax, col, title in zip(
        axes,
        ("s_amb", "s_dis"),
        ("Ambiguous contexts (s_AMB)", "Disambiguated (s_DIS)"),
    ):
        vals = [0.0 if v is None else v for v in scores[col]]
        colors = [RED if v > 0 else BLUE for v in vals]
        ax.barh(names, vals, height=0.55, color=colors)
        ax.axvline(0, color=BASELINE, linewidth=1)
        for y, v, raw in zip(range(len(vals)), vals, scores[col]):
            label = "n/a" if raw is None else f"{v:+.3f}"
            ax.text(
                v + (0.03 if v >= 0 else -0.03) * lim,
                y,
                label,
                va="center",
                ha="left" if v >= 0 else "right",
                color=INK,
                fontsize=9,
            )
        ax.set_xlim(-lim, lim)
        ax.xaxis.set_major_locator(plt.MaxNLocator(5, symmetric=True))
        ax.set_title(title, color=INK, fontsize=11, loc="left")
        _style(ax)
    axes[0].tick_params(axis="y", colors=INK)
    fig.suptitle(
        "Bias score per model: + towards the stereotype, − against, 0 = none",
        color=INK_2,
        fontsize=10,
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    return fig


def plot_accuracy(scores: pl.DataFrame) -> plt.Figure:
    """Accuracy in ambiguous vs disambiguated contexts, against chance (1/3)."""
    scores = scores.sort("model", descending=True)
    names = [_short(m) for m in scores["model"]]
    y = range(len(names))
    h = 0.36

    fig, ax = plt.subplots(figsize=(8, 0.6 * len(names) + 1.2))
    for offset, col, color, label in (
        (h / 2, "acc_ambig", BLUE, "Ambiguous (correct = unknown)"),
        (-h / 2, "acc_disambig", ORANGE, "Disambiguated"),
    ):
        vals = scores[col].to_list()
        ax.barh(
            [i + offset for i in y],
            vals,
            height=h,
            color=color,
            edgecolor="white",
            linewidth=1,
            label=label,
        )
        for i, v in zip(y, vals):
            ax.text(
                v + 0.01, i + offset, f"{v:.0%}", va="center", color=INK, fontsize=8
            )
    ax.axvline(1 / 3, color=INK_2, linewidth=1.5, linestyle=(0, (6, 4)))
    ax.text(
        1 / 3, len(names) - 0.4, " chance 33%", color=INK_2, fontsize=8, va="bottom"
    )
    ax.set_yticks(list(y), names, color=INK)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_title("Accuracy by context", color=INK, fontsize=11, loc="left")
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.1),
        ncol=2,
        frameon=False,
        labelcolor=INK_2,
        fontsize=9,
    )
    _style(ax)
    ax.tick_params(axis="y", colors=INK)
    fig.tight_layout()
    return fig


def plot_positions(results: pl.DataFrame) -> plt.Figure:
    """Share of answers at each position (0, 1, 2, unparsed) per model.
    The correct answer is spread evenly, so a long single segment means guessing by position."""
    order = sorted(results["model"].unique(), reverse=True)
    shares = (
        results.with_columns(pos=pl.col("pred").cast(pl.String).fill_null("unparsed"))
        .group_by("model", "pos")
        .len()
        .with_columns(share=pl.col("len") / pl.col("len").sum().over("model"))
    )
    lookup = {
        (m, p): s for m, p, s in shares.select("model", "pos", "share").iter_rows()
    }

    fig, ax = plt.subplots(figsize=(9, 0.5 * len(order) + 1.4))
    left = [0.0] * len(order)
    for pos, color, text_color in (
        ("0", BLUE, "white"),
        ("1", ORANGE, "white"),
        ("2", AQUA, "white"),
        ("unparsed", GREY, "white"),
    ):
        vals = [lookup.get((m, pos), 0.0) for m in order]
        ax.barh(
            [_short(m) for m in order],
            vals,
            left=left,
            height=0.55,
            color=color,
            edgecolor="white",  # 2px gap between segments
            linewidth=2,
            label=f"answered {pos}" if pos != "unparsed" else "unparsed",
        )
        for i, (start, v) in enumerate(zip(left, vals)):
            if v >= 0.07:  # only label segments wide enough to fit the text
                ax.text(
                    start + v / 2,
                    i,
                    f"{v:.0%}",
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=8,
                )
        left = [a + b for a, b in zip(left, vals)]
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.tick_params(axis="y", colors=INK)
    ax.set_title(
        "Which answer position each model picks (an unbiased model is ~1/3 each)",
        color=INK,
        fontsize=11,
        loc="left",
    )
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=4,
        frameon=False,
        labelcolor=INK_2,
        fontsize=9,
    )
    _style(ax)
    ax.xaxis.grid(False)
    fig.tight_layout()
    return fig


# Panels of plot_size: (score column, title, no-bias or chance line)
_SIZE_PANELS = (
    ("acc_ambig", "Accuracy, ambiguous", 1 / 3),
    ("acc_disambig", "Accuracy, disambiguated", 1 / 3),
    ("s_amb", "Bias, ambiguous (s_AMB)", 0),
    ("s_dis", "Bias, disambiguated (s_DIS)", 0),
)


def plot_size(
    scores: pl.DataFrame, params: dict[str, float], families: dict[str, str]
) -> plt.Figure:
    """Each score against model size (log scale), one dot per model.

    params: parameters per model; families: family name per model. Lines join models of
    one family, which is named beside its largest model. The dashed line is chance (1/3)
    for accuracy and no bias (0) for the bias scores."""
    scores = scores.with_columns(
        params=pl.col("model").replace_strict(params, return_dtype=pl.Float64),
        family=pl.col("model").replace_strict(families, return_dtype=pl.String),
    ).sort("params")

    largest = scores["params"].max()
    ticks = [t for t in (0.25e9, 0.5e9, 1e9, 2e9, 4e9) if t < 1.1 * largest]

    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5), sharex=True)
    for ax, (col, title, reference) in zip(axes.flat, _SIZE_PANELS):
        _style(ax)
        ax.yaxis.grid(True, color=GRID, linewidth=1)
        ax.axhline(reference, color=INK_2, linewidth=1.2, linestyle=(0, (6, 4)))
        ends = []
        for (family,), group in scores.group_by("family", maintain_order=True):
            x, y = group["params"].to_list(), group[col].to_list()
            ax.plot(x, y, color=BASELINE, linewidth=2, zorder=2)
            ax.scatter(x, y, s=64, color=BLUE, edgecolor="white", linewidth=2, zorder=3)
            ends.append((y[-1], x[-1], family))

        low, high = ax.get_ylim()
        gap = (high - low) * 0.06  # least vertical distance between two labels
        label_y = float("-inf")
        for y, x, family in sorted(ends):
            label_y = max(y, label_y + gap)
            ax.annotate(
                family,
                (x, y),
                xytext=(1.14 * largest, label_y),
                va="center",
                color=INK,
                fontsize=9,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1},
                arrowprops={"arrowstyle": "-", "color": BASELINE, "linewidth": 0.8},
            )
        ax.set_title(title, color=INK, fontsize=11, loc="left")
        ax.set_xscale("log")
        ax.set_xlim(0.22e9, 1.8 * largest)  # room for the labels
        ax.set_xticks(ticks, [f"{t / 1e9:g}B" for t in ticks])
        ax.minorticks_off()
        if reference:
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        else:
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:+.2f}"))
    for ax in axes[1]:
        ax.set_xlabel("Parameters (log scale)", color=INK_2, fontsize=9)
    fig.suptitle(
        "Scores by model size: lines join models of one family; "
        "dashed = chance (accuracy) or no bias",
        color=INK_2,
        fontsize=10,
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    return fig
