"""Domain-level burden testing of pathogenic against benign missense variants.

The question is whether pathogenic missense variants concentrate inside
conserved domains more than benign ones do. For each domain the test is
hypergeometric, and three choices about how it is set up decide what the
resulting p-value means.

**Each domain is tested against its own gene's background, not a global one.**
Genes differ enormously in how heavily they have been sequenced and in what
fraction of their variants anyone has bothered to classify. Pooling all 60
genes into one background would let a single well-studied gene with many
pathogenic variants make its own domains look enriched purely because that
gene contributes most of the pathogenic mass. The population for a domain in
*FBN1* is the missense variants of *FBN1*.

**Only variants on the gene's dominant transcript are counted.** Protein
positions are transcript-relative (see :mod:`domain_burden.hgvs`), and the
domain intervals were fetched for the protein of that one transcript. A
variant reported against a different isoform has a position in a different
coordinate system and cannot be placed on this protein.

**Domains may overlap, so a variant can belong to more than one.** CDD regions
nest and overlap routinely — a small motif inside a larger fold. Each domain is
tested independently against the whole-gene background, so overlapping domains
are not independent tests. This inflates nothing in the individual p-values but
does mean the FDR correction is conservative-to-anticonservative in a way that
depends on the overlap structure; the permutation control in
:func:`permutation_null` is the check that matters, because it is subject to
exactly the same overlap structure.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import hypergeom


def _bh_fdr(pvalues: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values.

    Implemented here rather than pulled from statsmodels to keep the
    dependency surface small and the arithmetic inspectable. The cumulative
    minimum from the largest p-value down enforces monotonicity, without which
    a q-value can come out smaller than one from a more significant test.
    """
    p = np.asarray(pvalues, dtype=float)
    n = p.size
    if n == 0:
        return p
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(ranked)
    out[order] = np.clip(ranked, 0, 1)
    return out


def assign_domains(
    variants: pd.DataFrame, domains: pd.DataFrame
) -> pd.DataFrame:
    """Label each variant with the domains containing its residue position.

    Returns one row per (variant, domain) pair for in-domain variants, plus one
    row per variant with ``domain = None`` when it falls in no domain. A
    variant inside two nested domains therefore contributes two rows — see the
    module docstring on overlap.

    Parameters
    ----------
    variants
        Requires ``variation_id``, ``gene``, ``position``, ``significance``.
        ``variation_id`` is carried through because it is the key
        :func:`permutation_null` re-joins permuted labels on; without it a
        cached assignment could only be re-labelled positionally, which is
        exactly the silent-failure mode the permutation control exists to rule
        out.
    domains
        Requires ``gene``, ``domain``, ``cdd_id``, ``start``, ``end``. Interval
        membership is inclusive at both ends: ``start <= position <= end``.
    """
    hits: list[dict] = []
    dom_by_gene = {g: d for g, d in domains.groupby("gene")}

    for row in variants.itertuples(index=False):
        gene_domains = dom_by_gene.get(row.gene)
        matched = False
        if gene_domains is not None:
            inside = gene_domains[
                (gene_domains.start <= row.position) & (gene_domains.end >= row.position)
            ]
            for d in inside.itertuples(index=False):
                hits.append(
                    {
                        "variation_id": row.variation_id,
                        "gene": row.gene,
                        "position": row.position,
                        "significance": row.significance,
                        "domain": d.domain,
                        "cdd_id": d.cdd_id,
                    }
                )
                matched = True
        if not matched:
            hits.append(
                {
                    "variation_id": row.variation_id,
                    "gene": row.gene,
                    "position": row.position,
                    "significance": row.significance,
                    "domain": None,
                    "cdd_id": None,
                }
            )
    return pd.DataFrame(hits)


def burden_table(
    variants: pd.DataFrame,
    domains: pd.DataFrame,
    *,
    focal: str = "pathogenic",
    other: str = "benign",
    min_variants: int = 10,
    assigned: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Hypergeometric burden of ``focal`` variants inside each domain.

    For a domain in gene *g* the population is *g*'s missense variants, the
    successes are its ``focal``-class variants, the draws are the variants
    falling inside the domain, and the statistic is how many of those draws are
    focal. The p-value is the upper tail: the probability of seeing at least
    this many focal variants in the domain by chance.

    Parameters
    ----------
    focal, other:
        Swapping these runs the symmetric counter-test — benign burden — which
        is what distinguishes a real structural signal from an artefact of
        where variants happen to get reported.
    min_variants:
        Domains with fewer total variants than this are not tested. With a
        handful of variants the hypergeometric cannot reach significance
        anyway, and including them only inflates the multiple-testing burden.
    assigned:
        A precomputed variant-to-domain assignment from :func:`assign_domains`.
        Which residue sits in which domain does not depend on the class labels,
        so under label permutation the assignment is invariant and recomputing
        it every iteration is wasted work. When supplied, the labels are taken
        from ``variants`` and re-joined onto it, so passing a stale assignment
        with the right positions but the wrong labels cannot silently happen.

    Returns
    -------
    One row per tested domain with counts, odds ratio, p-value and BH q-value.
    """
    if assigned is None:
        assigned = assign_domains(variants, domains)
    else:
        # Re-join the labels from `variants` rather than trusting the ones in
        # the cached assignment. Under permutation the caller changes the
        # labels and keeps the geometry; taking labels from the cache would
        # test the unpermuted data and produce a null that is not a null.
        labels = variants.set_index("variation_id")["significance"]
        assigned = assigned.drop(columns=["significance"]).join(
            labels, on="variation_id"
        )
    rows: list[dict] = []

    for gene, gene_vars in variants.groupby("gene"):
        n_focal = int((gene_vars.significance == focal).sum())
        n_other = int((gene_vars.significance == other).sum())
        population = n_focal + n_other
        if n_focal == 0 or n_other == 0:
            continue

        gene_hits = assigned[(assigned.gene == gene) & assigned.domain.notna()]
        for (domain, cdd_id), grp in gene_hits.groupby(["domain", "cdd_id"]):
            in_focal = int((grp.significance == focal).sum())
            in_other = int((grp.significance == other).sum())
            draws = in_focal + in_other
            if draws < min_variants:
                continue

            # P(X >= in_focal) where X ~ Hypergeom(population, n_focal, draws).
            # sf(k) is P(X > k), so the inclusive upper tail needs sf(k-1).
            pval = float(hypergeom.sf(in_focal - 1, population, n_focal, draws))

            out_focal = n_focal - in_focal
            out_other = n_other - in_other
            # Haldane-Anscombe continuity correction: without it a domain with
            # zero benign variants — the most enriched case there is — yields an
            # infinite odds ratio that cannot be plotted or averaged.
            odds = ((in_focal + 0.5) * (out_other + 0.5)) / (
                (in_other + 0.5) * (out_focal + 0.5)
            )

            rows.append(
                {
                    "gene": gene,
                    "domain": domain,
                    "cdd_id": cdd_id,
                    f"in_domain_{focal}": in_focal,
                    f"in_domain_{other}": in_other,
                    f"outside_{focal}": out_focal,
                    f"outside_{other}": out_other,
                    "n_in_domain": draws,
                    "gene_population": population,
                    f"frac_{focal}_in_domain": in_focal / draws,
                    f"frac_{focal}_gene": n_focal / population,
                    "odds_ratio": odds,
                    "p_value": pval,
                }
            )

    table = pd.DataFrame(rows)
    if table.empty:
        return table
    table["q_value"] = _bh_fdr(table.p_value.to_numpy())
    return table.sort_values(["q_value", "p_value", "gene"]).reset_index(drop=True)


def permutation_null(
    variants: pd.DataFrame,
    domains: pd.DataFrame,
    *,
    n_permutations: int = 200,
    q_threshold: float = 0.05,
    seed: int = 0,
    min_variants: int = 10,
) -> dict:
    """Shuffle class labels within each gene and re-run the whole pipeline.

    This is the negative control. Labels are permuted *within* each gene, which
    holds fixed everything the test is not about — how many variants the gene
    has, where along the protein they sit, the domain layout, the overlap
    structure — and destroys only the association between class and position.
    If the observed significant-domain count is not clearly outside this null
    distribution, the signal is a property of the pipeline rather than of the
    biology.
    """
    rng = np.random.default_rng(seed)
    # Compute the geometry once: it is invariant under label permutation.
    assigned = assign_domains(variants, domains)
    observed = burden_table(
        variants, domains, min_variants=min_variants, assigned=assigned
    )
    n_observed = int((observed.q_value <= q_threshold).sum()) if not observed.empty else 0

    null_counts: list[int] = []
    for _ in range(n_permutations):
        shuffled = variants.copy()
        # Permute labels within gene, not globally: a global shuffle would also
        # scramble the between-gene pathogenic:benign ratio and make the null
        # easier to beat than it should be.
        shuffled["significance"] = (
            shuffled.groupby("gene")["significance"]
            .transform(lambda s: rng.permutation(s.to_numpy()))
        )
        tbl = burden_table(
            shuffled, domains, min_variants=min_variants, assigned=assigned
        )
        null_counts.append(int((tbl.q_value <= q_threshold).sum()) if not tbl.empty else 0)

    null = np.asarray(null_counts)
    return {
        "n_permutations": n_permutations,
        "q_threshold": q_threshold,
        "observed_significant_domains": n_observed,
        "null_mean": float(null.mean()),
        "null_median": float(np.median(null)),
        "null_q95": float(np.quantile(null, 0.95)),
        "null_max": int(null.max()),
        # Add-one empirical p-value: with n permutations the smallest
        # attainable value is 1/(n+1), which is honest about the resolution
        # rather than reporting an unearned zero.
        "empirical_p": float((1 + (null >= n_observed).sum()) / (n_permutations + 1)),
    }
