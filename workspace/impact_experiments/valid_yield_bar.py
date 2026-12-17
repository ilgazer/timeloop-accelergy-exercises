"""
Valid-mapping yield per DeepBench workload (grouped bar chart).

For each workload family (DeepSpeech, Face, OCR, Speaker-ID, Vision) plus a final
"Mean" group, draws one bar per method. Bar height = MEAN across the family's
per-layer valid yields (%), where a layer's yield is valid/total mappings averaged
over that layer's trials. Higher = better (more of the sampled mappings are valid).

To keep the comparison fair, only layers that ALL methods produced data for are
kept (common-layer intersection, applied per family); every method's bar is then
a mean over the identical layer set. The number of layers dropped per family is
reported to stdout.

The input is a DataFrame (impact_analysis.load_valid_yield) with one row per
run. The figure goes to `figdir`, and the function returns the PNG path.

Linear y-axis, 0–100 %. A companion text report (printed to stdout) lists the
complete-failure rate — the fraction of layer-trials that found ZERO valid
mappings — which the bar means alone don't surface.
"""
import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

sns.set_theme(style="ticks", context="paper", font_scale=1.2)


# ── Load ────────────────────────────────────────────────────────────────────────
# One row per (method, network, layer, trial); `valid`/`total` = valid vs sampled
# mappings for that run. Drop rows with no data and compute per-run yield %.
def make_figure(runs, figdir):
    OUT = os.path.join(str(figdir), "valid_yield_bar")
    os.makedirs(str(figdir), exist_ok=True)
    v = runs.copy()
    v = v.dropna(subset=["total", "valid"])
    v = v[v["total"] > 0].copy()
    v["yield"] = 100.0 * v["valid"] / v["total"]

    # Map raw run names to method labels used throughout.
    NAME = {"IMPACT": "IMPACT", "Ruby": "Ruby",
            "Timeloop": "Timeloop", "Baseline GA": "GA"}
    v["method"] = v["method"].map(NAME)


    def family(net, lay):
        """Group a layer into its workload family (this figure is DeepBench-only).
        Strips a trailing "-<index>" and merges the two Face-Recognition variants
        into a single "Face" family. Non-DeepBench networks return None -> dropped."""
        if net != "deepbench":
            return None
        s = re.sub(r"-\d+$", "", str(lay))
        if s.startswith("Face-Recognition"):
            return "Face"
        return s


    FAMS = ["DeepSpeech", "Face", "OCR", "Speaker-ID", "Vision"]
    v["grp"] = [family(n, l) for n, l in zip(v["network"], v["layer"])]
    v = v[v["grp"].isin(FAMS)].copy()

    # Collapse trials to one yield per (method, family, layer) by averaging the
    # layer's repeated runs (trial counts vary per layer, from 1 to ~17).
    per_layer = v.groupby(["method", "grp", "layer"])["yield"].mean().reset_index()

    GROUPS = FAMS + ["Mean"]   # "Mean" = pool of all plotted DeepBench layers
    METHODS = ["Ruby", "Timeloop", "GA", "IMPACT"]

    # ── Common-layer intersection ─────────────────────────────────────────────────
    # Keep only layers that ALL methods have data for (within each family), so every
    # method's bar is a mean over the identical layer set. Without this a method can
    # look better simply because its hardest layers are absent from its average —
    # a layer goes missing either because that method was never run on it or because
    # its only runs were complete failures removed by the total>0 filter above.
    n_methods = per_layer.groupby(["grp", "layer"])["method"].nunique()
    common_keys = set(n_methods[n_methods == len(METHODS)].index)   # (grp, layer) pairs

    before = per_layer.groupby("grp")["layer"].nunique()
    per_layer = per_layer[
        [(g, l) in common_keys for g, l in zip(per_layer["grp"], per_layer["layer"])]
    ].copy()
    after = per_layer.groupby("grp")["layer"].nunique()

    print("Common-layer filter — layers kept / dropped per family:")
    for g in FAMS:
        kept = int(after.get(g, 0))
        dropped = int(before.get(g, 0)) - kept
        print(f"  {g:11s} kept {kept:3d}  dropped {dropped:3d}")
    print(f"  {'TOTAL':11s} kept {int(after.sum()):3d}  dropped {int(before.sum() - after.sum()):3d}")

    # Colors match paper_palette for IMPACT/Ruby; GA/Timeloop are local (not in it).
    COLORS = {"Ruby": "#E8810E", "Timeloop": "#A9A9A9", "GA": "#70C0B0", "IMPACT": "#22509A"}


    def vals_for(m, g):
        """Per-layer yields for a method within a family; g=="Mean" -> all families."""
        d = per_layer[per_layer["method"] == m]
        if g != "Mean":
            d = d[d["grp"] == g]
        return d["yield"].values


    # ── Plot ─────────────────────────────────────────────────────────────────────────
    # One x-slot per group; the extra 0.2 gap before slot 5 sets the Mean group apart.
    xpos = np.array([0, 1, 2, 3, 4, 5.2])
    BW = 0.2
    # Symmetric offsets so the 4 method bars sit centered within each group slot.
    OFF = {"Ruby": -1.5 * BW, "Timeloop": -0.5 * BW, "GA": 0.5 * BW, "IMPACT": 1.5 * BW}

    fig, ax = plt.subplots(figsize=(14, 3.5))

    for m in METHODS:
        for g, x0 in zip(GROUPS, xpos):
            # Bar height = mean of the family's per-layer yields (unweighted by layer).
            mu = float(np.mean(vals_for(m, g)))
            xb = x0 + OFF[m]
            ax.bar(xb, mu, BW, color=COLORS[m],
                   edgecolor="#333333", linewidth=0.8, zorder=3)
            ax.text(xb, mu + 2, f"{mu:.1f}" if mu >= 1 else f"{mu:.1f}", ha="center",
                    va="bottom", fontsize=14, fontweight="bold", color="#1a1a1a")

    # light divider separating the per-family groups from the Mean group
    ax.axvline(4.6, color="#a58c8c", linewidth=1.0, linestyle="-", zorder=1)

    # y capped at 110 (not 100) to leave headroom for the value labels above bars.
    ax.set_ylim(0, 110)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.tick_params(axis="y", labelsize=16)
    ax.set_ylabel("valid-mapping yield %", fontsize=18)
    ax.set_xticks(xpos)
    ax.set_xticklabels(GROUPS, fontsize=16)
    ax.set_xlim(-0.55, 5.75)
    ax.yaxis.grid(True, which="major", linestyle="--", linewidth=0.5, alpha=0.3, zorder=0)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    handles = [mpatches.Patch(facecolor=COLORS[m], edgecolor="#333", label=m) for m in METHODS]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4,
              fontsize=18, frameon=False)

    fig.tight_layout()
    fig.savefig(f"{OUT}.png", dpi=200)
    fig.savefig(f"{OUT}.pdf", dpi=200)
    plt.close()
    print("Saved →", OUT + ".png")

    # ── Companion: complete-failure rate ────────────────────────────────────────────
    # Fraction of individual layer-trials that found zero valid mappings. This is a
    # different aggregation from the bars (raw trials, not per-layer means) and
    # deliberately spans ALL family layers (not just the common-layer set): its job is
    # to surface total failures the bars hide, including on layers the intersection
    # drops. A nonzero mean yield can still mask complete failures on some trials.
    v["zero"] = v["valid"] == 0
    print("\n% of layer-trials finding ZERO valid mappings (complete failure):")
    for g in GROUPS:
        row = f"  {g:11s}"
        for m in METHODS:
            d = v[v["method"] == m] if g == "Mean" else v[(v["method"] == m) & (v["grp"] == g)]
            row += f"  {m}: {d['zero'].mean()*100:4.0f}%"
        print(row)
    return OUT + ".png"
