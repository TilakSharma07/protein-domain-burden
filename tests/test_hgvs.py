"""Tests for parsing ClinVar Name strings.

The cases here are drawn from forms that actually occur in the archive — the
audit in the README counted 2,511,796 missense and 1,056,090 protein terms that
are *not* missense, and the second group is what these tests are mostly about.
A parser that accepts too much is more dangerous than one that accepts too
little, because the extra rows are silently wrong rather than absent.
"""

import pytest

from domain_burden.hgvs import (
    classify_significance,
    parse_missense,
    split_name,
)


class TestSplitName:
    def test_standard_name(self):
        parts = split_name("NM_014630.3(ZNF592):c.3136G>A (p.Gly1046Arg)")
        assert parts["transcript"] == "NM_014630.3"
        assert parts["gene"] == "ZNF592"
        assert parts["cdna"] == "c.3136G>A"
        assert parts["protein"] == "p.Gly1046Arg"

    def test_name_without_protein_term(self):
        parts = split_name("NM_000546.6(TP53):c.-28-1178G>A")
        assert parts["protein"] is None
        assert parts["cdna"] == "c.-28-1178G>A"

    def test_genomic_name_is_not_an_error(self):
        # Genomic-coordinate names are a legitimate ClinVar form that simply
        # carries no transcript. Returning None, not raising, is correct.
        assert split_name("NC_000017.11:g.43094464G>A") is None

    def test_chromosome_accession_with_protein_term_rejected(self):
        # Mitochondrial variants are written against the chromosome accession
        # and do carry a p. term, but NC_012920 is not a transcript: there is
        # no single protein to resolve it to. Accepting it would give a protein
        # position with no coordinate system behind it.
        assert split_name("NC_012920.1:m.8993T>G (p.Leu156Arg)") is None
        assert parse_missense("NC_012920.1:m.8993T>G (p.Leu156Arg)") is None

    def test_gene_region_accession_rejected(self):
        assert split_name("NG_008376.4:g.5000G>A") is None

    def test_predicted_transcript_accepted(self):
        # XM_ is a predicted model transcript — a real coordinate system, just
        # a less curated one.
        parts = split_name("XM_005260738.2(GENE):c.100G>A (p.Gly34Arg)")
        assert parts is not None and parts["transcript"] == "XM_005260738.2"

    def test_cytogenetic_description_returns_none(self):
        assert split_name("GRCh38/hg38 17q21.31(chr17:43044295-43125364)x1") is None

    def test_leading_and_trailing_whitespace_tolerated(self):
        parts = split_name("  NM_000546.6(TP53):c.818G>A (p.Arg273His)  ")
        assert parts is not None and parts["transcript"] == "NM_000546.6"


class TestParseMissense:
    def test_missense_parsed(self):
        change = parse_missense("NM_000546.6(TP53):c.818G>A (p.Arg273His)")
        assert change is not None
        assert (change.ref_aa3, change.position, change.alt_aa3) == ("Arg", 273, "His")
        assert change.transcript == "NM_000546.6"
        assert change.gene == "TP53"

    def test_one_letter_codes_resolve(self):
        change = parse_missense("NM_000546.6(TP53):c.818G>A (p.Arg273His)")
        assert change.ref_aa1 == "R"
        assert change.alt_aa1 == "H"

    # Each of these is a distinct variant class that shares the surface shape
    # of a missense substitution. Admitting any of them would put a variant
    # with a different mechanism into a test premised on residue substitution.
    @pytest.mark.parametrize(
        "protein_term",
        [
            "p.Gly1046=",        # synonymous
            "p.Arg273Ter",       # stop gain
            "p.Arg273*",         # stop gain, alternate notation
            "p.Arg273fs",        # frameshift
            "p.Arg273del",       # in-frame deletion
            "p.Arg273_Ser274del",
            "p.Arg273dup",
            "p.Met1?",           # start loss
            "p.Ter394ext*12",    # stop-loss extension
            "p.Arg273_Ser274insGly",
        ],
    )
    def test_non_missense_protein_terms_rejected(self, protein_term):
        name = f"NM_000546.6(TP53):c.818G>A ({protein_term})"
        assert parse_missense(name) is None

    def test_stop_gain_rejected_despite_matching_shape(self):
        # 'Ter' matches [A-Z][a-z]{2} exactly like a residue code does; this is
        # the case a shape-only regex gets wrong.
        assert parse_missense("NM_000546.6(TP53):c.817C>T (p.Arg273Ter)") is None

    def test_reference_equal_to_alternate_rejected(self):
        assert parse_missense("NM_000546.6(TP53):c.818G>A (p.Arg273Arg)") is None

    def test_unknown_three_letter_code_rejected(self):
        assert parse_missense("NM_000546.6(TP53):c.818G>A (p.Xyz273His)") is None

    def test_name_without_protein_term_returns_none(self):
        assert parse_missense("NM_000546.6(TP53):c.-28-1178G>A") is None

    def test_selenocysteine_accepted(self):
        # Sec is a real residue and appears in selenoproteins; rejecting it
        # would silently drop a small but legitimate class.
        change = parse_missense("NM_004593.3(SEPHS2):c.185C>T (p.Sec62Leu)")
        assert change is not None and change.ref_aa1 == "U"

    def test_transcript_is_retained_with_position(self):
        # Positions are meaningless without the transcript they are relative to
        # (see the module docstring); the parser must return them together.
        change = parse_missense("NM_001165963.4(SCN1A):c.4633G>A (p.Val1545Met)")
        assert change.transcript == "NM_001165963.4"
        assert change.position == 1545

    def test_large_position_parsed(self):
        change = parse_missense("NM_001267550.2(TTN):c.100000G>A (p.Gly33334Arg)")
        assert change is not None and change.position == 33334


class TestClassifySignificance:
    @pytest.mark.parametrize(
        "value",
        ["Pathogenic", "Likely pathogenic", "Pathogenic/Likely pathogenic",
         "pathogenic", "Pathogenic; risk factor"],
    )
    def test_pathogenic_forms(self, value):
        assert classify_significance(value) == "pathogenic"

    @pytest.mark.parametrize(
        "value",
        ["Benign", "Likely benign", "Benign/Likely benign", "benign"],
    )
    def test_benign_forms(self, value):
        assert classify_significance(value) == "benign"

    def test_conflicting_is_not_pathogenic(self):
        # The string contains 'pathogenicity'; a substring test would call this
        # pathogenic and put a genuinely disputed variant on the positive side.
        assert (
            classify_significance("Conflicting classifications of pathogenicity")
            is None
        )

    @pytest.mark.parametrize(
        "value",
        ["Uncertain significance", "not provided", "drug response", "other",
         "risk factor", "-", "", "   ", "Affects", "association"],
    )
    def test_non_directional_values_return_none(self, value):
        assert classify_significance(value) is None
