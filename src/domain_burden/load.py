"""Loading missense variants from a ClinVar ``variant_summary`` archive.

The archive is a ~420 MB gzipped TSV with 43 columns and roughly 4.5 million
rows, most of which this analysis does not want. Reading it with pandas in one
call needs several gigabytes; the streaming reader here keeps the parsed
missense subset only, which fits comfortably.

One filtering decision is load-bearing. ClinVar reports the same variant once
per genome assembly, so a variant present on both GRCh37 and GRCh38 appears
twice with identical protein consequences. Counting both would double every
observation and halve every p-value. Rows are restricted to a single assembly.
"""

from __future__ import annotations

import gzip
from pathlib import Path

import pandas as pd

from .hgvs import classify_significance, parse_missense

# Columns read from the archive. Selecting by name (not position) because the
# archive has gained columns over releases and positional indexing silently
# shifts when it does.
_WANTED = [
    "#AlleleID",
    "Type",
    "Name",
    "GeneSymbol",
    "ClinicalSignificance",
    "Assembly",
    "ReviewStatus",
    "VariationID",
]


def load_missense(
    path: str | Path,
    *,
    assembly: str = "GRCh38",
    directional_only: bool = True,
) -> pd.DataFrame:
    """Stream a ClinVar archive into a table of missense variants.

    Parameters
    ----------
    assembly:
        Restricted to one assembly to avoid counting each variant twice
        (see module docstring).
    directional_only:
        When true, keep only variants classified pathogenic/likely-pathogenic
        or benign/likely-benign. VUS and conflicting records carry no
        directional evidence and cannot contribute to a burden contrast. Set
        false to retain them for reporting counts.

    Returns
    -------
    A frame with one row per missense variant, carrying the parsed transcript,
    protein position, reference and alternate residues, and the reduced
    significance label.
    """
    path = Path(path)
    rows: list[tuple] = []

    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", errors="replace") as fh:
        header = fh.readline().rstrip("\n").split("\t")
        idx = {name: header.index(name) for name in _WANTED if name in header}
        missing = [n for n in _WANTED if n not in idx]
        if missing:
            raise ValueError(f"archive is missing expected columns: {missing}")

        for line in fh:
            fields = line.rstrip("\n").split("\t")
            # A short row means the line was truncated; skipping is safer than
            # indexing into it and getting a neighbouring column's value.
            if len(fields) < len(header):
                continue
            if fields[idx["Assembly"]] != assembly:
                continue

            change = parse_missense(fields[idx["Name"]])
            if change is None:
                continue

            label = classify_significance(fields[idx["ClinicalSignificance"]])
            if directional_only and label is None:
                continue

            rows.append(
                (
                    fields[idx["VariationID"]],
                    fields[idx["GeneSymbol"]],
                    change.transcript,
                    change.position,
                    change.ref_aa3,
                    change.alt_aa3,
                    label,
                    fields[idx["ReviewStatus"]],
                )
            )

    df = pd.DataFrame(
        rows,
        columns=[
            "variation_id",
            "gene",
            "transcript",
            "position",
            "ref_aa3",
            "alt_aa3",
            "significance",
            "review_status",
        ],
    )
    # The same variant can appear on several rows (one per submitted
    # phenotype). Deduplicate on the variant identity, not on the row.
    return df.drop_duplicates(subset=["variation_id", "transcript", "position"])


def select_genes(
    variants: pd.DataFrame,
    *,
    min_pathogenic: int = 30,
    min_benign: int = 30,
    max_genes: int = 60,
) -> pd.DataFrame:
    """Choose genes that can actually support a burden contrast.

    A gene needs pathogenic *and* benign missense variants: with only one class
    there is nothing to contrast and a hypergeometric test on it is undefined.
    Genes are ranked by pathogenic count, since that is the quantity the test's
    power depends on.

    Returns a frame with one row per selected gene and its dominant transcript
    — the transcript carrying the most variants, which is the coordinate system
    the domain annotations must match.
    """
    counts = (
        variants.pivot_table(
            index="gene",
            columns="significance",
            values="variation_id",
            aggfunc="count",
            fill_value=0,
        )
        .rename(columns={"pathogenic": "n_pathogenic", "benign": "n_benign"})
        .reset_index()
    )
    for col in ("n_pathogenic", "n_benign"):
        if col not in counts.columns:
            counts[col] = 0

    eligible = counts[
        (counts.n_pathogenic >= min_pathogenic) & (counts.n_benign >= min_benign)
    ].copy()

    # The dominant transcript per gene. Ties are broken by accession so the
    # selection is deterministic across runs rather than dependent on row order.
    dominant = (
        variants.groupby(["gene", "transcript"])
        .size()
        .reset_index(name="n_variants")
        .sort_values(["gene", "n_variants", "transcript"], ascending=[True, False, True])
        .drop_duplicates(subset=["gene"])
    )

    out = eligible.merge(dominant[["gene", "transcript", "n_variants"]], on="gene")
    out["n_total"] = out.n_pathogenic + out.n_benign
    return (
        out.sort_values(["n_pathogenic", "gene"], ascending=[False, True])
        .head(max_genes)
        .reset_index(drop=True)
    )
