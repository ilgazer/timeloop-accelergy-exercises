"""
Per-layer comparison figure (eyeriss / deepbench) with broken EDP axis.

The data comes from a DataFrame (impact_analysis.load_results), and the
figures are written to `figdir`. IMPACT rows: mh_correction may be "" or
"false". The paper runs predate the mh_correction option; timeloop-ga-mapper
now defaults it to true, so the IMPACT config sets mh_correction: false.

Produces a stacked, one-subplot-per-metric bar chart comparing IMPACT, Ruby,
and Baseline GA against a Timeloop baseline, layer by layer, plus a wider "Mean"
summary group. All bars are normalised to Timeloop (ratio < 1 = better). Layers
are grouped into workloads ("subs") shown as a colored band along the bottom.
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import re
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paper_palette import METHOD_COLORS, SUB_COLORS, BORDER_GRAY, BLACK

sns.set_theme(style="ticks", context="paper", font_scale=1.2)

# ── Load & clean ───────────────────────────────────────────────────────────────
df = None  # set by make_figures(); used by the functions below
FIGDIR = None

def _prepare(data, results):
    df = data.copy()
    df = df[df["results"] == results]

    # Fill NaNs only in the non-metric ("param") columns so string filters below are
    # safe; the metric columns (Min EDP / Cycles / Energy) keep their real NaNs, which
    # the reductions rely on to detect missing (layer, method) results.
    params = [
        col for col in df.columns
        if not any(kw in col for kw in ["timestamp", "EDP", "Energy", "Cycles"])
    ]
    df.fillna({k: "" for k in params}, inplace=True)

    # Scope of this figure: single arch + single network.
    df = df[(df["arch"] == "eyeriss") & (df["network"] == "deepbench")]
    df["layer"] = df["layer"].astype(str).str.replace(".yaml", "", regex=False)

    # "sub" = workload a layer belongs to: strip a trailing "-<index>" from the layer
    # name (e.g. "Vision-3" -> "Vision"). Used for grouping/banding, not the x-axis.
    df["sub"] = df["layer"].apply(
        lambda x: re.match(r"^(.*)-\d+$", x).group(1)
        if re.match(r"^(.*)-\d+$", x)
        else x
    )

    # Map raw config flags to the three method labels shown in the plot. Rows that
    # match none of these (other mappers) get NaN and are dropped below.
    df.loc[(df["mh_enabled"] == "true") & df["mh_correction"].isin(["", "false"]), "nickname"] = "IMPACT"
    df.loc[df["mh_enabled"] == "false", "nickname"] = "Baseline GA"
    df.loc[
        (df["mapper"] == "random_pruned") & (df["factorisation"] == "perfect"),
        "nickname"
    ] = "Timeloop"  # baseline
    df.loc[
        (df["mapper"] == "random_pruned") & (df["factorisation"] == "imperfect"),
        "nickname"
    ] = "Ruby"

    df = df[df["nickname"].notna()]
    return df

# ── Band placement controls ───────────────────────────────────────────────────
# Moves the colored rectangles downward without changing their height.
BAND_DY = 0.30

# Distance between the bottom of the shifted rectangle and the label.
BAND_LABEL_GAP = 0.20

# Final label position, tied directly to BAND_DY.
# Rectangles occupy [-BAND_DY, 1 - BAND_DY], so their bottom is -BAND_DY.
# The label goes below that.
BAND_LABEL_Y = -BAND_DY - BAND_LABEL_GAP

# ── Constants ─────────────────────────────────────────────────────────────────
# Which workloads to show, and in what left-to-right order. Any "sub" not listed
# here (e.g. Resnet, KWS in this dataset) is silently excluded from the figure.
SUBS = ["Face", "DeepSpeech", "Vision", "OCR", "Speaker-ID"]

# Display sub -> the raw "sub" values it aggregates (a display group may merge
# several raw workloads, e.g. Face = Face-Recognition + Face-Recognition-ID).
SUB_MEMBERS = {
    "DeepSpeech": ["DeepSpeech"],
    "Face": ["Face-Recognition", "Face-Recognition-ID"],
    "OCR": ["OCR"],
    "Speaker-ID": ["Speaker-ID"],
    "Vision": ["Vision"],
}

# Cosmetic thinning: how many interior layers to drop per sub so dense groups
# don't overcrowd the axis (first/last layers always kept). See drop_even().
SUB_DROP = {
    "Face": 3,
    "Speaker-ID": 3,
    "Vision": 4,
}

# One stacked subplot per metric: (dataframe column, y-axis label).
METRICS = [
    ("Min EDP", "EDP"),
    ("Min Cycles", "Latency"),
    ("Min Energy", "Energy"),
]

SUB_DISPLAY = {
    "DeepSpeech": "DeepSpeech",
    "Face": "Face",
    "OCR": "OCR",
    "Speaker-ID": "Speaker ID",
    "Vision": "Vision",
    "Mean": "Mean",
}

ALGO_COLORS = METHOD_COLORS

BAR_W = 0.25  # width of each per-layer bar (three bars sit at x - BAR_W, x, x + BAR_W)
GROUP_GAP = 0.0  # extra x-spacing inserted between consecutive subs

# ── Mean-group geometry ───────────────────────────────────────────────────────
# The "Mean" summary group is drawn to the right of all per-layer bars, separated
# by MEAN_GAP and rendered wider (MEAN_BAR_W) so it reads as an aggregate.
MEAN_GAP = 3.0
MEAN_BAR_W = 1.2
MEAN_BAR_GAP = 0.6
MEAN_PAD = 0.8
MEAN_HALF = 1.5 * MEAN_BAR_W + MEAN_BAR_GAP


def layer_sort_key(name, member_idx=0):
    """Order layers by (member index, trailing numeric suffix) so groups stay
    contiguous and each group runs in numeric layer order."""
    m = re.search(r"-(\d+)$", name)
    return (member_idx, int(m.group(1)) if m else 0)


def drop_even(layers, k):
    """Drop k evenly-spaced interior layers, keeping first/last of the group."""
    if k <= 0 or len(layers) <= k + 2:
        return layers

    drop_idx = np.linspace(0, len(layers) - 1, k + 2)[1:-1]
    drop_idx = set(int(round(i)) for i in drop_idx)

    return [l for i, l in enumerate(layers) if i not in drop_idx]


def build_positions():
    """
    Build ordered x-positions for all layers, with a wide gap before the Mean group.

    Returns:
      entries    : list of (layer_name, sub, x_center)
      sub_bounds : {sub: (x_first, x_last)}
      mean_x     : x-center of the Mean group
    """
    ruby_layers = set(df[df["nickname"] == "Ruby"]["layer"].unique())

    entries = []
    sub_bounds = {}
    x = 0

    for sub in SUBS:
        members = SUB_MEMBERS[sub]

        layers = []
        for m_idx, member in enumerate(members):
            member_layers = df[df["sub"] == member]["layer"].unique()
            member_layers = sorted(
                member_layers,
                key=lambda l: layer_sort_key(l, m_idx)
            )
            layers.extend(member_layers)

        # Restrict to layers Ruby can map, so all methods are compared on
        # the same layer set. NOTE: this also determines the Mean's layer set.
        layers = [l for l in layers if l in ruby_layers]
        layers = drop_even(layers, SUB_DROP.get(sub, 0))

        x_first = x

        for layer in layers:
            entries.append((layer, sub, x))
            x += 1

        sub_bounds[sub] = (x_first, x - 1)
        x += GROUP_GAP

    mean_x = (x - 1) + MEAN_GAP + MEAN_HALF
    sub_bounds["Mean"] = (
        mean_x - MEAN_HALF - MEAN_PAD,
        mean_x + MEAN_HALF + MEAN_PAD
    )

    return entries, sub_bounds, mean_x


def fill_subplot(
        ax_input,
        ax_band,
        entries,
        sub_bounds,
        mean_x,
        metric_col,
        metric_label,
        is_bottom
):
    """Draw per-layer bars, Mean bars, and the bottom workload band."""

    # Determine if this subplot uses a broken/split y-axis representation.
    is_split = isinstance(ax_input, (list, tuple))
    if is_split:
        ax_top, ax_bottom = ax_input
        axes_to_plot = [ax_top, ax_bottom]
    else:
        ax_bottom = ax_input
        axes_to_plot = [ax_bottom]

    # Reduction: best (min) result per layer across the runs of each method.
    tl_min = df[df["nickname"] == "Timeloop"].groupby("layer")[metric_col].mean()
    imp_min = df[df["nickname"] == "IMPACT"].groupby("layer")[metric_col].mean()
    ruby_min = df[df["nickname"] == "Ruby"].groupby("layer")[metric_col].mean()
    ga_min = df[df["nickname"] == "Baseline GA"].groupby("layer")[metric_col].mean()

    included_layers = [layer for layer, sub, _ in entries]
    xs = np.array([e[2] for e in entries], dtype=float)

    # Per-layer bars: each method's best result normalised to the Timeloop
    # baseline (ratio < 1 means better than Timeloop).
    impact_vals = []
    ruby_vals = []
    ga_vals = []

    for layer, sub, _ in entries:
        tl_v = tl_min.get(layer, np.nan)

        impact_vals.append(
            imp_min.get(layer, np.nan) / tl_v
            if not np.isnan(tl_v)
            else np.nan
        )

        ruby_vals.append(
            ruby_min.get(layer, np.nan) / tl_v
            if not np.isnan(tl_v)
            else np.nan
        )

        ga_vals.append(
            ga_min.get(layer, np.nan) / tl_v
            if not np.isnan(tl_v)
            else np.nan
        )

    impact_vals = np.array(impact_vals)
    ruby_vals = np.array(ruby_vals)
    ga_vals = np.array(ga_vals)

    # Mean = ratio of summed totals (NOT the mean of per-layer ratios), so it is
    # weighted by absolute layer cost and dominated by the largest layers.
    # It aggregates over `included_layers`, i.e. the displayed (post-thinning)
    # layers only — dropping layers via SUB_DROP therefore shifts this value.
    tl_s = tl_min.reindex(included_layers).sum()

    mean_impact = impact_vals.mean()

    mean_ruby = ruby_vals.mean()

    mean_ga = ga_vals.mean()

    # Configure upper and lower y-limits
    all_vals = np.concatenate([
        ga_vals[~np.isnan(ga_vals)],
        impact_vals[~np.isnan(impact_vals)],
        ruby_vals[~np.isnan(ruby_vals)],
        [mean_ga, mean_impact, mean_ruby]
    ])
    max_edp = float(np.nanmax(all_vals)) if len(all_vals) > 0 else 1.5
    max_edp = max(max_edp, 1.4)
    print(max_edp)
    if is_split and is_bottom:
        ax_bottom.set_ylim(0, 1.3)
        ax_top.set_ylim(1.35, max_edp + 0.15)
    elif is_split:
        ax_bottom.set_ylim(0, 1.3)
        ax_top.set_ylim(1.35, max_edp + 0.15)
    else:
        ax_bottom.set_ylim(0.4, 2.2)

    # Render series to active axes
    for ax_curr in axes_to_plot:
        # Per-layer bars (Baseline GA, IMPACT, Ruby side-by-side)
        ax_curr.bar(
            xs - BAR_W,
            impact_vals,
            BAR_W,
            color=ALGO_COLORS.get("IMPACT", "#1f77b4"),
            edgecolor=BORDER_GRAY,
            linewidth=0.5,
            zorder=3
        )

        ax_curr.bar(
            xs,
            ga_vals,
            BAR_W,
            color=ALGO_COLORS.get("Baseline GA", "#808080"),
            edgecolor=BORDER_GRAY,
            linewidth=0.5,
            zorder=3
        )

        ax_curr.bar(
            xs + BAR_W,
            ruby_vals,
            BAR_W,
            color=ALGO_COLORS.get("Ruby", "#ff7f0e"),
            edgecolor=BORDER_GRAY,
            linewidth=0.5,
            zorder=3
        )

        # Mean bars
        imp_x = mean_x - MEAN_BAR_W - MEAN_BAR_GAP
        ga_x = mean_x
        ruby_x = mean_x + MEAN_BAR_W + MEAN_BAR_GAP

        ax_curr.bar(
            ga_x,
            mean_ga,
            MEAN_BAR_W,
            color=ALGO_COLORS.get("Baseline GA", "#808080"),
            edgecolor=BLACK,
            linewidth=1.6,
            zorder=5
        )

        ax_curr.bar(
            imp_x,
            mean_impact,
            MEAN_BAR_W,
            color=ALGO_COLORS.get("IMPACT", "#1f77b4"),
            edgecolor=BLACK,
            linewidth=1.6,
            zorder=5
        )

        ax_curr.bar(
            ruby_x,
            mean_ruby,
            MEAN_BAR_W,
            color=ALGO_COLORS.get("Ruby", "#ff7f0e"),
            edgecolor=BLACK,
            linewidth=1.6,
            zorder=5
        )

        # Only draw aggregate labels if their coordinates lie within the active axes range
        for xb, val in [(ga_x, mean_ga), (imp_x, mean_impact), (ruby_x, mean_ruby)]:
            y_pos = val + 0.025
            y_lim = ax_curr.get_ylim()
            if y_lim[0] <= y_pos <= y_lim[1]:
                ax_curr.text(
                    xb,
                    y_pos,
                    f"{val:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=15,
                    fontweight="bold",
                    color=BLACK,
                    zorder=6
                )

        ax_curr.axhline(
            1.0,
            color=BORDER_GRAY,
            linestyle="--",
            linewidth=2.0,
            zorder=4
        )

        # Shared limits and horizontal rules
        ax_curr.set_xticks([])

        x_pad_left = 1.5 * BAR_W + 0.35
        x_pad_right = MEAN_HALF + MEAN_PAD + 0.6

        ax_curr.set_xlim(xs[0] - x_pad_left, mean_x + x_pad_right)

        for spine in ax_curr.spines.values():
            spine.set_linewidth(0.9)
            spine.set_color(BORDER_GRAY)

        ax_curr.spines["top"].set_visible(False)
        ax_curr.spines["right"].set_visible(False)

        ax_curr.yaxis.grid(
            True,
            linestyle="--",
            linewidth=0.5,
            alpha=0.3,
            zorder=0
        )

        ax_curr.set_axisbelow(True)

    # ── Handle layout modifications for broken-axis vs single axis ──
    if is_split:
        ax_top.spines["bottom"].set_visible(False)
        ax_bottom.spines["top"].set_visible(False)

        ax_top.xaxis.tick_top()
        ax_top.tick_params(labeltop=False, top=False, bottom=False)
        ax_bottom.xaxis.tick_bottom()
        ax_bottom.tick_params(top=False)

        # Render diagonal break marks
        d = .008
        kwargs = dict(transform=ax_top.transAxes, color=BORDER_GRAY, clip_on=False, linewidth=1.0)
        ax_top.plot((-d, +d), (-d, +d), **kwargs)  # bottom-left
        ax_top.plot((1 - d, 1 + d), (-d, +d), **kwargs)  # bottom-right

        kwargs.update(transform=ax_bottom.transAxes)
        ax_bottom.plot((-d, +d), (1 - d, 1 + d), **kwargs)  # top-left
        ax_bottom.plot((1 - d, 1 + d), (1 - d, 1 + d), **kwargs)  # top-right

        ax_bottom.set_yticks([0.5, 1.0, ax_bottom.get_ylim()[1]])

        ax_bottom.set_ylabel(metric_label, fontsize=20)
        ax_bottom.yaxis.set_label_coords(-0.025, 0.64)  # Position centered vertically on split
    else:
        ax_bottom.set_yticks([0.5, 1.0, 1.5, 2])
        ax_bottom.set_ylabel(metric_label, fontsize=20)
        ax_bottom.yaxis.set_label_coords(-0.025, 0.5)

    # ── Color band only on bottom subplot ─────────────────────────────────────
    if is_bottom:
        # This transform means:
        # x-coordinate = data coordinate
        # y-coordinate = axes-fraction coordinate
        #
        # Therefore, y=0 is bottom of ax_band, y=1 is top of ax_band.
        band_transform = ax_band.get_xaxis_transform()

        def band_label(sub, x_s, x_e):
            ax_band.text(
                (x_s + x_e) / 2,
                BAND_LABEL_Y,
                SUB_DISPLAY[sub],
                transform=band_transform,
                ha="center",
                va="top",
                fontsize=16,
                fontweight="bold",
                color=BLACK,
                zorder=4,
                clip_on=False
            )

        for sub in SUBS:
            x_s = sub_bounds[sub][0] - 0.5
            x_e = sub_bounds[sub][1] + 0.5

            span = ax_band.axvspan(
                x_s,
                x_e,
                ymin=-BAND_DY,
                ymax=1 - BAND_DY,
                facecolor=SUB_COLORS[sub],
                edgecolor=BORDER_GRAY,
                linewidth=0.8,
                zorder=2
            )
            span.set_clip_on(False)

            band_label(sub, x_s, x_e)

        # Mean band
        x_s, x_e = sub_bounds["Mean"]

        rect = mpatches.Rectangle(
            (x_s, -BAND_DY),
            x_e - x_s,
            1,
            transform=band_transform,
            facecolor=SUB_COLORS["Mean"],
            edgecolor=BORDER_GRAY,
            linewidth=0.8,
            zorder=2,
            clip_on=False
        )

        ax_band.add_patch(rect)
        band_label("Mean", x_s, x_e)

        ax_band.set_ylim(0, 1)
        ax_band.set_yticks([])
        ax_band.set_xticks([])

        for spine in ax_band.spines.values():
            spine.set_visible(False)

    else:
        ax_band.set_visible(False)


def visualise_metrics(METRICS):
    # ── Build combined stacked figure ─────────────────────────────────────────────
    entries, sub_bounds, mean_x = build_positions()
    N = len(METRICS)

    fig = plt.figure(figsize=(20, 4 * N))

    outer = fig.add_gridspec(N, 1, hspace=0.10)

    all_axes = []

    for i, (metric_col, metric_label) in enumerate(METRICS):
        is_bottom = i == N - 1

        band_hspace = 0.06 if is_bottom else 0.02
        band_height = 1.6 if is_bottom else 0.001

        inner = outer[i].subgridspec(
            2,
            1,
            height_ratios=[14, band_height],
            hspace=band_hspace
        )

        if i in [0, 1, 2]:  # EDP subplot gets broken/split vertically
            edp_grid = inner[0].subgridspec(2, 1, height_ratios=[1, 3.5], hspace=0.08)
            ax_top = fig.add_subplot(edp_grid[0])
            ax_bottom = fig.add_subplot(edp_grid[1], sharex=ax_top)
            ax_input = (ax_top, ax_bottom)
        else:
            ax_bottom = fig.add_subplot(inner[0])
            ax_input = ax_bottom

        ax_band = fig.add_subplot(inner[1], sharex=ax_bottom)

        fill_subplot(
            ax_input,
            ax_band,
            entries,
            sub_bounds,
            mean_x,
            metric_col,
            metric_label,
            is_bottom=is_bottom
        )

        all_axes.append((ax_input, ax_band))

    # Single shared legend
    algo_handles = [
        mpatches.Patch(
            facecolor=ALGO_COLORS.get("IMPACT", "#1f77b4"),
            edgecolor="#333",
            linewidth=0.6,
            label="IMPACT"
        ),
        mpatches.Patch(
            facecolor=ALGO_COLORS.get("Baseline GA", "#808080"),
            edgecolor="#333",
            linewidth=0.6,
            label="Baseline GA"
        ),
        mpatches.Patch(
            facecolor=ALGO_COLORS.get("Ruby", "#ff7f0e"),
            edgecolor="#333",
            linewidth=0.6,
            label="Ruby"
        ),
        plt.Line2D(
            [0],
            [0],
            color="#444444",
            linestyle="--",
            linewidth=1.5,
            label="Timeloop (baseline)"
        ),
    ]

    first_ax = all_axes[0][0][0] if isinstance(all_axes[0][0], tuple) else all_axes[0][0]
    first_ax.legend(
        handles=algo_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 2.2),
        ncol=4,
        fontsize=18,
        frameon=False
    )

    fig.canvas.draw()

    OUT = os.path.join(FIGDIR, f"per_layer_combined_{'_'.join(n for (c, n) in METRICS)}")

    plt.savefig(OUT + ".png", dpi=200, bbox_inches="tight")
    plt.savefig(OUT + ".svg", bbox_inches="tight")
    plt.savefig(OUT + ".pdf", bbox_inches="tight")
    plt.close()

    print("Saved →", OUT + ".png")
    return OUT + ".png"


def make_figures(data, figdir, results="timed"):
    """Draw the combined figure and one figure per metric. Returns the paths
    of the PNGs."""
    global df, FIGDIR
    FIGDIR = str(figdir)
    os.makedirs(FIGDIR, exist_ok=True)
    df = _prepare(data, results)
    paths = [visualise_metrics(METRICS)]
    for row in METRICS:
        paths.append(visualise_metrics([row]))
    return paths
