"""Run the whole analysis: ClinVar release in, burden tables and figures out.

    python run_analysis.py --clinvar path/to/variant_summary.txt.gz

Everything except the first two stages is offline. GenPept records are cached
under data/raw/genpept/, so a rerun after the first fetch needs no network, and
a change to the record parser can be reapplied without refetching 60 proteins.

Stages
------
1. load      parse the release, keep directional missense on one assembly
2. genes     select genes with enough of both classes; fetch their proteins
3. check     verify the parsed reference residue matches the protein sequence
4. burden    hypergeometric test per domain, BH-corrected within the study
5. controls  label permutation, and the symmetric benign counter-test
6. figures   lollipop panels and the forest plot

The coordinate check in stage 3 is the one that can invalidate everything
downstream: if the residue ClinVar names at position N is not the residue at
position N of the protein we fetched, the variant is being placed in the wrong
coordinate system and any domain assignment built on it is meaningless.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from domain_burden.burden import assign_domains, burden_table, permutation_null
from domain_burden.hgvs import AA3_TO_AA1
from domain_burden.load import load_missense, select_genes
from domain_burden.ncbi import (
    fetch_genpept,
    parse_domains,
    parse_sequence,
    protein_for_transcript,
)

ROOT = Path(__file__).parent
RESULTS = ROOT / "results"
PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "figures"
CACHE = ROOT / "data" / "raw" / "genpept"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--clinvar", required=True, help="variant_summary.txt.gz")
    ap.add_argument("--min-pathogenic", type=int, default=30)
    ap.add_argument("--min-benign", type=int, default=30)
    ap.add_argument("--max-genes", type=int, default=60)
    ap.add_argument("--min-variants", type=int, default=10,
                    help="minimum variants in a domain for it to be tested")
    ap.add_argument("--permutations", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    for d in (RESULTS, PROCESSED, FIGURES, CACHE):
        d.mkdir(parents=True, exist_ok=True)

    print("[1/6] loading ClinVar release")
    variants = load_missense(args.clinvar)
    variants.to_parquet(PROCESSED / "missense.parquet", index=False)
    print(f"      {len(variants):,} directional missense variants")

    print("[2/6] selecting genes and fetching protein records")
    genes = select_genes(
        variants,
        min_pathogenic=args.min_pathogenic,
        min_benign=args.min_benign,
        max_genes=args.max_genes,
    )
    genes.to_csv(RESULTS / "gene_set.csv", index=False)
    print(f"      {len(genes)} genes")

    domain_rows, check_rows = [], []
    keep = set(zip(genes.gene, genes.transcript, strict=True))
    analysis = variants[
        [(g, t) in keep for g, t in zip(variants.gene, variants.transcript, strict=True)]
    ].copy()

    for row in genes.itertuples(index=False):
        protein = protein_for_transcript(row.transcript)
        if protein is None:
            print(f"      ! no protein for {row.gene} {row.transcript} — skipped")
            continue
        record = fetch_genpept(protein, cache_dir=CACHE)
        sequence = parse_sequence(record)
        for dom in parse_domains(record, protein):
            domain_rows.append(
                {"gene": row.gene, "transcript": row.transcript, "protein": protein,
                 "domain": dom.name, "cdd_id": dom.cdd_id,
                 "start": dom.start, "end": dom.end}
            )

        # Stage 3, inlined per gene: every variant's parsed reference residue
        # must equal the residue at that position in the fetched protein.
        sub = analysis[analysis.gene == row.gene]
        matched = in_range = out_of_range = 0
        for v in sub.itertuples(index=False):
            if v.position > len(sequence):
                # A position past the end of the protein is not a mismatch, it
                # is a variant in a different coordinate system; counted apart
                # so it cannot be averaged away into the match rate.
                out_of_range += 1
                continue
            in_range += 1
            matched += sequence[v.position - 1] == AA3_TO_AA1.get(v.ref_aa3, "?")
        n_domains = sum(1 for d in domain_rows if d["gene"] == row.gene)
        check_rows.append(
            {"gene": row.gene, "transcript": row.transcript, "protein": protein,
             "status": "ok" if matched == in_range and not out_of_range else "check",
             "n_checked": in_range, "n_match": matched,
             "n_mismatch": in_range - matched, "n_out_of_range": out_of_range,
             "match_rate": matched / in_range if in_range else float("nan"),
             "protein_length": len(sequence), "n_domains": n_domains}
        )

    domains = pd.DataFrame(domain_rows)
    check = pd.DataFrame(check_rows)
    domains.to_parquet(PROCESSED / "domains.parquet", index=False)
    check.to_csv(RESULTS / "coordinate_check.csv", index=False)
    analysis.to_parquet(PROCESSED / "analysis_variants.parquet", index=False)

    print("[3/6] coordinate agreement")
    overall = check.n_match.sum() / check.n_checked.sum()
    print(f"      {check.n_checked.sum():,} residues checked, match rate {overall:.5f}")
    if overall < 0.999:
        raise SystemExit(
            f"Coordinate check failed: match rate {overall:.4f}. Variant positions "
            "are not in the same coordinate system as the fetched proteins; "
            "every downstream domain assignment would be meaningless."
        )

    print("[4/6] burden table")
    assigned = assign_domains(analysis, domains)
    table = burden_table(analysis, domains, min_variants=args.min_variants,
                         assigned=assigned)
    table.to_csv(RESULTS / "domain_burden.csv", index=False)
    n_sig = int((table.q_value <= 0.05).sum())
    print(f"      {len(table)} domains tested, {n_sig} significant at q<=0.05")

    print("[5/6] controls")
    perm = permutation_null(analysis, domains, n_permutations=args.permutations,
                            min_variants=args.min_variants, seed=args.seed)
    json.dump(perm, open(RESULTS / "permutation_control.json", "w"), indent=2)
    print(f"      permutation: observed {perm['observed_significant_domains']}, "
          f"null mean {perm['null_mean']:.3f}, empirical p={perm['empirical_p']:.4g}")

    benign = burden_table(analysis, domains, focal="benign", other="pathogenic",
                          min_variants=args.min_variants, assigned=assigned)
    benign.to_csv(RESULTS / "benign_burden.csv", index=False)

    # Join on cdd_id as well as name: a domain name can recur within one gene
    # under different CDD models, and joining on (gene, domain) alone produces
    # a cartesian product.
    key = ["gene", "domain", "cdd_id"]
    both = table.merge(
        benign[key + ["q_value", "odds_ratio"]], on=key,
        suffixes=("_path", "_ben"), validate="one_to_one",
    )
    both.to_csv(RESULTS / "burden_both_directions.csv", index=False)
    path_sig = set(map(tuple, table.loc[table.q_value <= 0.05, key].values))
    ben_sig = set(map(tuple, benign.loc[benign.q_value <= 0.05, key].values))
    summary = {
        "domains_tested": len(table),
        "pathogenic_enriched": len(path_sig),
        "benign_enriched": len(ben_sig),
        "enriched_in_both": len(path_sig & ben_sig),
        "enriched_in_neither": len(table) - len(path_sig | ben_sig),
    }
    json.dump(summary, open(RESULTS / "direction_summary.json", "w"), indent=2)
    print(f"      benign counter-test: {summary['benign_enriched']} benign-enriched, "
          f"{summary['enriched_in_both']} overlapping with pathogenic-enriched")

    print("[6/6] figures")
    # Imported here rather than at module scope so the analysis stages do not
    # depend on matplotlib, and resolved against this file's directory so the
    # script runs from any working directory.
    sys.path.insert(0, str(ROOT))
    from plots import render_all  # noqa: PLC0415
    render_all(analysis, domains, both, check, FIGURES)
    print(f"      wrote {FIGURES}/fig1_lollipop.png and fig2_burden_forest.png")


if __name__ == "__main__":
    main()
