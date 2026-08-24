"""Tests for the ClinVar loader and the GenPept record parser.

The loader tests use a small synthetic archive written to a temporary path, so
they run without the 300 MB release file and without network. The GenPept tests
parse a trimmed but structurally faithful record: real feature blocks, real
db_xref lines, and the two cases that must be rejected (a fuzzy boundary and a
region with no CDD cross-reference).
"""

import gzip

import pandas as pd
import pytest

from domain_burden.load import load_missense, select_genes
from domain_burden.ncbi import parse_domains, parse_sequence, protein_for_transcript

COLUMNS = [
    "#AlleleID", "Type", "Name", "GeneID", "GeneSymbol", "HGNC_ID",
    "ClinicalSignificance", "ClinSigSimple", "LastEvaluated", "RS# (dbSNP)",
    "nsv/esv (dbVar)", "RCVaccession", "PhenotypeIDS", "PhenotypeList",
    "Origin", "OriginSimple", "Assembly", "ChromosomeAccession", "Chromosome",
    "Start", "Stop", "ReferenceAllele", "AlternateAllele", "Cytogenetic",
    "ReviewStatus", "NumberSubmitters", "Guidelines", "TestedInGTR",
    "OtherIDs", "SubmitterCategories", "VariationID", "PositionVCF",
    "ReferenceAlleleVCF", "AlternateAlleleVCF",
]


def row(**kw):
    base = dict.fromkeys(COLUMNS, "-")
    base.update({"Type": "single nucleotide variant", "Assembly": "GRCh38"})
    base.update(kw)
    return base


def write_archive(path, rows):
    df = pd.DataFrame(rows)[COLUMNS]
    with gzip.open(path, "wt") as fh:
        df.to_csv(fh, sep="\t", index=False)
    return path


@pytest.fixture
def archive(tmp_path):
    rows = [
        row(Name="NM_1.1(G1):c.1A>G (p.Arg10His)", GeneSymbol="G1",
            ClinicalSignificance="Pathogenic", VariationID="1"),
        row(Name="NM_1.1(G1):c.2A>G (p.Leu20Pro)", GeneSymbol="G1",
            ClinicalSignificance="Benign", VariationID="2"),
        # GRCh37 duplicate of VariationID 1 — same variant, second assembly.
        row(Name="NM_1.1(G1):c.1A>G (p.Arg10His)", GeneSymbol="G1",
            ClinicalSignificance="Pathogenic", VariationID="1", Assembly="GRCh37"),
        # Uncertain significance — not directional, must be dropped.
        row(Name="NM_1.1(G1):c.3A>G (p.Ser30Cys)", GeneSymbol="G1",
            ClinicalSignificance="Uncertain significance", VariationID="3"),
        # Synonymous — parses as a protein term but is not missense.
        row(Name="NM_1.1(G1):c.4A>G (p.Ser30=)", GeneSymbol="G1",
            ClinicalSignificance="Pathogenic", VariationID="4"),
        row(Name="NM_2.1(G2):c.1A>G (p.Gly5Asp)", GeneSymbol="G2",
            ClinicalSignificance="Likely pathogenic", VariationID="5"),
    ]
    return write_archive(tmp_path / "variant_summary.txt.gz", rows)


class TestLoadMissense:
    def test_only_directional_missense_survives(self, archive):
        got = load_missense(archive)
        assert sorted(got.variation_id.astype(int)) == [1, 2, 5]

    def test_second_assembly_does_not_double_count(self, archive):
        got = load_missense(archive)
        assert (got.variation_id.astype(int) == 1).sum() == 1, (
            "each variant is reported once per assembly; counting both would "
            "double every observation"
        )

    def test_parsed_fields_present(self, archive):
        got = load_missense(archive)
        first = got[got.variation_id.astype(int) == 1].iloc[0]
        assert first.gene == "G1"
        assert int(first.position) == 10
        assert first.significance == "pathogenic"
        assert first.transcript == "NM_1.1"

    def test_columns_selected_by_name_not_position(self, tmp_path):
        # ClinVar has gained columns across releases; a positional read would
        # silently shift. Append an extra column and confirm the load is
        # unaffected.
        rows = [row(Name="NM_1.1(G1):c.1A>G (p.Arg10His)", GeneSymbol="G1",
                    ClinicalSignificance="Pathogenic", VariationID="1")]
        df = pd.DataFrame(rows)[COLUMNS]
        df.insert(3, "SomeNewColumn2027", "x")
        p = tmp_path / "shifted.txt.gz"
        with gzip.open(p, "wt") as fh:
            df.to_csv(fh, sep="\t", index=False)
        assert len(load_missense(p)) == 1


class TestSelectGenes:
    def test_requires_both_classes(self):
        v = pd.DataFrame({
            "gene": ["A"] * 40 + ["B"] * 40,
            "transcript": ["NM_1.1"] * 40 + ["NM_2.1"] * 40,
            "significance": ["pathogenic"] * 40 + ["pathogenic"] * 20 + ["benign"] * 20,
            "position": list(range(80)),
            "variation_id": list(range(80)),
        })
        got = select_genes(v, min_pathogenic=10, min_benign=10, max_genes=10)
        assert got.gene.tolist() == ["B"], "a gene with no benign variants has no contrast"

    def test_dominant_transcript_is_the_most_common_one(self):
        v = pd.DataFrame({
            "gene": ["A"] * 30,
            "transcript": ["NM_9.9"] * 20 + ["NM_1.1"] * 10,
            "significance": ["pathogenic"] * 15 + ["benign"] * 15,
            "position": list(range(30)),
            "variation_id": list(range(30)),
        })
        got = select_genes(v, min_pathogenic=5, min_benign=5, max_genes=5)
        assert got.transcript.iloc[0] == "NM_9.9"


GENPEPT = """LOCUS       NP_000537                393 aa            linear   PRI 01-JAN-2026
DEFINITION  cellular tumor antigen p53 isoform a [Homo sapiens].
ACCESSION   NP_000537
FEATURES             Location/Qualifiers
     source          1..393
                     /organism="Homo sapiens"
     Region          6..30
                     /region_name="P53_TAD"
                     /note="p53 transactivation motif; pfam08563"
                     /db_xref="CDD:285106"
     Region          109..288
                     /region_name="P53"
                     /note="p53 DNA-binding domain; cd08367"
                     /db_xref="CDD:176262"
     Region          <320..358
                     /region_name="P53_tetramer_fuzzy"
                     /note="fuzzy boundary; must be rejected"
                     /db_xref="CDD:999999"
     Region          370..380
                     /region_name="NoCddRegion"
                     /note="no cross-reference; must be rejected"
     Site            order(120,141,143)
                     /site_type="DNA binding"
                     /db_xref="CDD:176262"
ORIGIN
        1 meepqsdpsv epplsqetfs dlwkllpenn vlsplpsqam ddlmlspddi eqwftedpgp
       61 deaprmpeaa ppvapapaap tpaapapaps wplsssvpsq ktyqgsygfr lgflhsgtak
//
"""


class TestParseDomains:
    def test_cdd_backed_regions_kept(self):
        got = parse_domains(GENPEPT, "NP_000537")
        assert [d.name for d in got] == ["P53_TAD", "P53"]

    def test_coordinates_parsed(self):
        p53 = [d for d in parse_domains(GENPEPT, "NP_000537") if d.name == "P53"][0]
        assert (p53.start, p53.end) == (109, 288)
        assert p53.cdd_id == "176262"

    def test_fuzzy_boundary_rejected(self):
        # '<320' means the region may start before residue 320. Treating it as
        # exactly 320 would assign variants to a domain whose extent is unknown.
        assert "P53_tetramer_fuzzy" not in [d.name for d in parse_domains(GENPEPT, "NP_000537")]

    def test_region_without_cdd_xref_rejected(self):
        assert "NoCddRegion" not in [d.name for d in parse_domains(GENPEPT, "NP_000537")]

    def test_site_features_are_not_domains(self):
        # Site blocks carry CDD cross-references too but describe individual
        # residues, not intervals.
        assert all(d.start < d.end for d in parse_domains(GENPEPT, "NP_000537"))

    def test_empty_record_yields_nothing(self):
        assert parse_domains("", "NP_000537") == []


class TestParseSequence:
    def test_sequence_is_concatenated_and_uppercased(self):
        seq = parse_sequence(GENPEPT)
        assert seq.startswith("MEEPQSDPSV")
        assert " " not in seq and seq.isalpha()

    def test_residue_lookup_matches_known_position(self):
        # TP53 residue 1 is M; residue 61 begins the second ORIGIN line.
        seq = parse_sequence(GENPEPT)
        assert seq[0] == "M"
        assert seq[60] == "D"


class TestProteinAccession:
    def test_accession_is_recorded_on_each_domain(self):
        # Domains are only interpretable against the protein they were parsed
        # from; carrying the accession keeps that link explicit.
        assert {d.accession for d in parse_domains(GENPEPT, "NP_000537")} == {"NP_000537"}

    def test_protein_lookup_signature_is_transcript_only(self):
        # The protein accession is derived from the transcript, never chosen
        # independently — a different isoform gives coordinates that look
        # plausible and are wrong.
        import inspect
        assert list(inspect.signature(protein_for_transcript).parameters) == ["transcript"]
