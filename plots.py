"""Figures for the domain burden analysis.

Two figures, deliberately different in what they carry. The lollipop panels
show that pathogenic and benign variants occupy different parts of the *same*
protein — the claim is spatial, so it needs the protein drawn. The forest plot
ranks effect sizes across genes with intervals, so it answers "how strong" and
"how certain" rather than "where".

Domain boxes are coloured by burden direction, which means the figure and the
statistics cannot drift apart: the colour is read from the q-values, not
hard-coded.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
from scipy.stats import norm

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

C_PATH, C_BEN, C_NS = "#B2182B", "#2166AC", "#BDBDBD"

# Genes shown as lollipop panels. Each one carries both a pathogenic-enriched
# and a benign-enriched domain, which is the whole point of the figure; a gene
# with only one direction would make the same picture look like coverage bias.
PANEL_GENES = ["TP53", "GRIN2B", "KCNB1"]


def _style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 300,
        "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.spines.top": False, "axes.spines.right": False,
        "figure.facecolor": "white", "savefig.bbox": "tight",
    })


def _direction_colour(both: pd.DataFrame, gene: str, cdd_id: str) -> str:
    row = both[(both.gene == gene) & (both.cdd_id.astype(str) == str(cdd_id))]
    if row.empty:
        return C_NS
    r = row.iloc[0]
    if r.q_value_path <= 0.05:
        return C_PATH
    if r.q_value_ben <= 0.05:
        return C_BEN
    return C_NS


def lollipop(variants, domains, both, check, path: Path, genes=None) -> None:
    """Domain architecture with pathogenic above the axis and benign below."""
    _style()
    genes = genes or PANEL_GENES
    fig, axes = plt.subplots(len(genes), 1, figsize=(7.2, 7.6))
    fig.subplots_adjust(hspace=0.62, top=0.80, bottom=0.06)

    for ax, gene in zip(np.atleast_1d(axes), genes, strict=True):
        length = int(check.loc[check.gene == gene, "protein_length"].iloc[0])
        sub = variants[variants.gene == gene]

        for d in domains[domains.gene == gene].sort_values("start").itertuples(index=False):
            colour = _direction_colour(both, gene, d.cdd_id)
            ax.add_patch(mpl.patches.Rectangle(
                (d.start, -0.55), d.end - d.start, 1.1, facecolor=colour,
                alpha=0.28, edgecolor=colour, lw=0.8, zorder=1))
            ax.text((d.start + d.end) / 2, 0, d.domain[:22], ha="center",
                    va="center", fontsize=5.5, zorder=4, color="#1a1a1a")

        ax.axhline(0, color="#555555", lw=1.0, zorder=2)
        peak = 0
        for sig, sign, colour in [("pathogenic", 1, C_PATH), ("benign", -1, C_BEN)]:
            counts = sub.loc[sub.significance == sig, "position"].value_counts().sort_index()
            if counts.empty:
                continue
            peak = max(peak, int(counts.values.max()))
            # Stems are scaled within each panel, so heights are comparable
            # inside a panel but not across panels; the per-panel note states
            # the tallest stem so the scale is never ambiguous.
            heights = sign * (0.55 + counts.values * 2.2 / counts.values.max())
            ax.vlines(counts.index, sign * 0.55, heights, color=colour, lw=0.6,
                      alpha=0.75, zorder=3)
            ax.plot(counts.index, heights, "o", ms=2.2, color=colour, zorder=5)

        n_path = int((sub.significance == "pathogenic").sum())
        n_ben = int((sub.significance == "benign").sum())
        ax.set_xlim(-length * 0.02, length * 1.02)
        ax.set_ylim(-3.3, 3.3)
        ax.set_yticks([])
        ax.spines[["left", "right", "top"]].set_visible(False)
        ax.text(0.0, 1.10, f"$\\it{{{gene}}}$", transform=ax.transAxes,
                fontsize=8, va="bottom")
        ax.text(1.0, 1.11,
                f"{n_path} pathogenic \u00b7 {n_ben} benign \u00b7 tallest stem = {peak} variants",
                transform=ax.transAxes, fontsize=6, va="bottom", ha="right",
                color="#555555")
        ax.set_xlabel("residue position", fontsize=7)

    fig.suptitle(
        "Pathogenic and benign missense variants concentrate in different conserved domains",
        fontsize=9, y=0.975)
    handles = [
        mpl.lines.Line2D([], [], color=C_PATH, marker="o", ms=3.5, lw=0.8,
                         label="pathogenic / likely pathogenic"),
        mpl.lines.Line2D([], [], color=C_BEN, marker="o", ms=3.5, lw=0.8,
                         label="benign / likely benign"),
        mpl.patches.Patch(facecolor=C_PATH, alpha=0.28, edgecolor=C_PATH,
                          label="domain: pathogenic-enriched (q\u22640.05)"),
        mpl.patches.Patch(facecolor=C_BEN, alpha=0.28, edgecolor=C_BEN,
                          label="domain: benign-enriched (q\u22640.05)"),
        mpl.patches.Patch(facecolor=C_NS, alpha=0.28, edgecolor=C_NS,
                          label="domain: not tested (<10 variants)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.925),
               ncol=2, frameon=False, fontsize=6.5, handlelength=1.4,
               columnspacing=2.0)
    fig.savefig(path)
    plt.close(fig)


def _log_or_ci(row) -> tuple[float, float]:
    """Woolf 95% interval on the log odds ratio, Haldane-Anscombe corrected.

    The same +0.5 correction the point estimate uses, so the interval is
    consistent with the marker rather than being computed on a different table.
    """
    a = row.in_domain_pathogenic + 0.5
    b = row.in_domain_benign + 0.5
    c = row.outside_pathogenic + 0.5
    d = row.outside_benign + 0.5
    se = np.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    z = norm.ppf(0.975)
    centre = np.log(row.odds_ratio_path)
    return float(np.exp(centre - z * se)), float(np.exp(centre + z * se))


def forest(both: pd.DataFrame, path: Path, top_n: int = 22) -> None:
    """Effect sizes with intervals for the most strongly enriched domains."""
    _style()
    top = both.nsmallest(top_n, "q_value_path").copy()
    top[["lo", "hi"]] = top.apply(lambda r: pd.Series(_log_or_ci(r)), axis=1)
    top = top.sort_values("odds_ratio_path").reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(7.0, 6.4))
    y = np.arange(len(top))
    # Domains with no benign variants have an interval that is unbounded above
    # in substance; the correction makes it finite, so the marker is drawn open
    # to keep that from reading as a real upper limit.
    zero_benign = top.in_domain_benign == 0
    for mask, face in [(~zero_benign, C_PATH), (zero_benign, "white")]:
        if not mask.any():
            continue
        ax.errorbar(
            top.odds_ratio_path[mask], y[mask],
            xerr=[top.odds_ratio_path[mask] - top.lo[mask],
                  top.hi[mask] - top.odds_ratio_path[mask]],
            fmt="o", ms=4, mfc=face, mec=C_PATH, mew=1.2 if face == "white" else 0.5,
            color=C_PATH, ecolor=C_PATH, elinewidth=1.0, capsize=2, zorder=3)

    ax.axvline(1, color="#555555", lw=1.0, ls="--", zorder=1)
    ax.set_yticks(y)
    ax.set_yticklabels([f"$\\it{{{r.gene}}}$  {r.domain[:26]}"
                        for r in top.itertuples(index=False)], fontsize=6.5)
    ax.set_xscale("log")
    ax.set_xticks([1, 10, 100, 1000, 10000])
    ax.set_xticklabels(["1", "10", "100", "1k", "10k"])
    ax.set_xlabel("odds ratio: pathogenic missense inside domain vs elsewhere in the same gene",
                  fontsize=7)
    ax.set_ylim(-0.8, len(top) - 0.2)
    ax.spines[["right", "top"]].set_visible(False)
    for i, r in enumerate(top.itertuples(index=False)):
        ax.text(1.01, i, f" {r.in_domain_pathogenic}/{r.n_in_domain}",
                transform=ax.get_yaxis_transform(), fontsize=5.5, va="center",
                color="#555555")
    n_sig = int((both.q_value_path <= 0.05).sum())
    ax.set_title(f"The {len(top)} most strongly pathogenic-enriched conserved domains\n"
                 f"(of {len(both)} tested; {n_sig} significant at q\u22640.05)",
                 loc="left", fontsize=8.5)
    ax.text(1.0, -0.085,
            "open marker = no benign variants in domain (interval unbounded above)"
            "   \u00b7   labels: pathogenic / total variants in domain",
            transform=ax.transAxes, fontsize=5.8, ha="right", color="#555555")
    fig.savefig(path)
    plt.close(fig)


def render_all(variants, domains, both, check, out_dir: Path) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lollipop(variants, domains, both, check, out_dir / "fig1_lollipop.png")
    forest(both, out_dir / "fig2_burden_forest.png")
