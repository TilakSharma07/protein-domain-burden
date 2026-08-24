# protein-domain-burden

**Do pathogenic missense variants concentrate in conserved protein domains, and
can that concentration survive the controls that usually kill it?**

Yes to the first, and yes to the second — but only once the analysis is built so
that the obvious ways of getting a false positive are ruled out rather than
assumed away. This repository maps 23,264 ClinVar missense variants across 60
genes onto conserved domains parsed from the corresponding RefSeq proteins, and
tests each domain for pathogenic enrichment against its own gene's background.

**Result: 62 of 174 tested domains are enriched for pathogenic missense at
q ≤ 0.05.** A label permutation puts the null mean at 0.005 domains. A symmetric
counter-test finds 28 domains enriched for *benign* missense, and the two sets
do not overlap at all — which is the evidence that the signal is directional
rather than an artefact of where variants happen to be reported.

```bash
pip install -e ".[dev]"
python run_analysis.py --clinvar path/to/variant_summary.txt.gz
pytest                     # 80 tests, no network
```

![Domain architecture with pathogenic above and benign below the axis](figures/fig1_lollipop.png)

Three proteins, each carrying both a pathogenic-enriched and a benign-enriched
domain. In *GRIN2B*, pathogenic variants pile into the ligand-binding domain
(PBP2, OR 88.8, q = 5.1e-43) while benign variants pile into the cytoplasmic
tail (NMDAR2_C, OR 107, q = 5.1e-39) — the same protein, opposite directions,
which is difficult to explain as ascertainment bias.

## What the analysis actually does

| Stage | What it produces |
|---|---|
| load | 217,362 directional missense variants from the release |
| genes | 60 genes with ≥30 pathogenic and ≥30 benign; 59 have CDD-backed domains |
| check | 23,264 residues verified against the fetched protein sequence |
| burden | 174 domains tested, 62 significant (median OR 10.5) |
| controls | permutation null and the benign counter-test |
| figures | lollipop panels and the forest plot |

Top pathogenic-enriched domains:

| Gene | Domain | Pathogenic / total in domain | OR | q |
|---|---|---|---|---|
| *KIF1A* | KISc_KIF1A_KIF1B | 131 / 131 | 6951 | 2.1e-58 |
| *TP53* | P53 | 233 / 270 | 42.2 | 2.6e-49 |
| *KCNB1* | Ion_trans | 84 / 89 | 398 | 5.9e-45 |
| *GRIN2B* | PBP2_iGluR_NMDA_Nr2 | 123 / 128 | 88.8 | 5.1e-43 |
| *CDKL5* | STKc_CDKL5 | 118 / 123 | 452 | 1.2e-42 |

![Effect sizes with confidence intervals for the most enriched domains](figures/fig2_burden_forest.png)

## The parts that were easy to get wrong

Most of the work here is in the guards, not the statistics. Each of these was a
decision that would have produced a plausible-looking wrong answer.

**Protein positions are only meaningful against one transcript.** ClinVar writes
`NM_000546.6(TP53):c.818G>A (p.Arg273His)` — the `273` is an offset into the
protein that *that* transcript encodes. Pool two isoforms of the same gene and
the coordinates silently disagree by however much the isoforms differ. The
analysis keeps only variants on each gene's dominant transcript, and resolves
the protein accession *from* that transcript rather than picking an isoform
independently.

**So the coordinate mapping is verified, not trusted.** For every variant, the
reference residue parsed from the ClinVar name must equal the residue at that
position in the fetched protein sequence. Across 23,264 residues the match rate
is 1.00000 — 0 mismatches, 0 positions past the end of the protein. The pipeline
aborts if this drops below 0.999, because a failure here means the variants and
the domains are in different coordinate systems and every downstream number is
meaningless.

**Several variant classes look exactly like missense.** `p.Arg273Ter` is a stop
gain; `p.Gly1046=` is synonymous; `p.Met1?` is a start loss. All match the shape
`p.` + three letters + digits + three letters that a naive regex accepts. They
have different mechanisms, so admitting them would contaminate a test premised
on residue substitution. The parser rejects them explicitly, and the test suite
asserts each rejection by name.

**`Conflicting classifications of pathogenicity` contains the word
"pathogenic".** A substring check calls it pathogenic and puts a genuinely
disputed variant on the positive side of the contrast. Significance mapping
checks conflicting first and drops everything non-directional.

**Chromosome accessions are not transcripts.** ClinVar writes mitochondrial
variants against `NC_012920` with a `p.` term attached. There is no single
protein to resolve a chromosome to, so those 10 rows (of 3,567,883 with a
protein term) are excluded rather than mapped to a guess. This was found by a
test, not by inspection.

**Domain boundaries are inclusive, and off-by-one moves exactly what is being
counted.** A domain spanning residues 109–288 contains both 109 and 288. Getting
this wrong shifts precisely the variants at the boundary — the ones a burden
test is trying to resolve. Asserted directly in `test_boundaries_are_inclusive`.

**Regions with fuzzy boundaries are dropped.** GenPept writes `<320..358` when
the region may start before residue 320. Treating that as exactly 320 assigns
variants to a domain whose extent is unknown.

**Not every `Region` feature is a conserved domain.** GenPept mixes evidence
classes under one feature type. Only regions carrying a `db_xref="CDD:…"`
cross-reference are kept, so "domain" means one thing throughout.

## Why the controls are the interesting part

A burden test like this fails in a specific way: pathogenic variants are
reported more often in genes and regions people study, so *any* well-studied
region looks enriched. Two controls separate signal from that.

**Label permutation.** Shuffle pathogenic/benign labels within each gene 200
times, keeping the geometry fixed, and re-run the entire pipeline including
multiple-testing correction.

| | Domains at q ≤ 0.05 |
|---|---|
| Observed | 62 |
| Null mean | 0.005 |
| Null max over 200 draws | 1 |
| Empirical p | 0.005 (the 1/201 resolution floor) |

**The benign counter-test.** The same test run in the opposite direction. If the
result were just "domains attract variant reports", the same domains would come
out both ways. They do not: 28 domains are benign-enriched and **none of them is
in the pathogenic-enriched set**. The benign-enriched set is also
interpretable on its own — GRIN2B/GRIN2A cytoplasmic tails, COL7A1 FN3 repeats,
the androgen receptor's ligand-binding region — regions where substitutions are
tolerated.

A performance note that is really a correctness note: permuting labels does not
change which domain a residue falls in, so the variant-to-domain assignment is
computed once and reused, taking the control from ~92 minutes to ~1.6. The
cached assignment carries `variation_id`, and permuted labels are re-joined on
it rather than being taken from the cache — if they were taken from the cache,
every draw would silently re-test the unpermuted data and the null would
collapse onto the observation.
`test_cached_assignment_does_not_leak_observed_labels` checks this by asserting
the null is not degenerate; introducing the bug deliberately makes it fail.

## Caveats

- **Ascertainment is not eliminated, only controlled for.** The permutation
  holds gene and geometry fixed, so it rules out "this domain is big" and "this
  gene is well studied". It does not rule out a domain being both well studied
  *and* preferentially submitted for pathogenic variants.
- **Overlapping domains are not independent tests.** A variant in two nested
  domains counts in both. BH correction assumes something weaker than
  independence but not nothing; the permutation control is subject to the same
  overlap structure, which is why it is the check that matters.
- **60 genes is not the genome.** Genes were selected for having enough of both
  classes, which biases toward well-characterised disease genes.
- **`KIF1A` OR 6951 is a boundary artefact, not a measurement.** 131 of 131
  in-domain variants are pathogenic; the odds ratio is finite only because of
  the continuity correction. Its interval is drawn open in the forest plot for
  this reason. Read it as "no benign variants here", not as a magnitude.
- **One gene contributes no domains.** Of 60 selected genes, 59 have at least
  one CDD-backed region. *ENG* has none in its GenPept record and drops out of
  domain-level testing — its 204 variants are loaded and coordinate-checked,
  they simply have nothing to be assigned to.

## Layout

```
src/domain_burden/
  hgvs.py     parse ClinVar Name strings; reject non-missense
  load.py     stream the release, one assembly, deduplicate, select genes
  ncbi.py     fetch GenPept records (cached), parse CDD-backed domains
  burden.py   assign variants to domains, hypergeometric test, BH, permutation
plots.py      the two figures
run_analysis.py
tests/        80 tests, no network, no release file needed
```

## Data

ClinVar `variant_summary.txt.gz` (release 2026-08), NCBI. GenPept records are
fetched from NCBI E-utilities at ≤2 requests/second and cached under
`data/raw/genpept/`, so a rerun needs no network and a parser change can be
reapplied without refetching. Neither the release file nor the cache is
committed.
