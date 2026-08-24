"""Tests for domain assignment and the burden statistics.

Two things are worth being careful about here. Domain membership is an
inclusive interval, so an off-by-one at either boundary moves exactly the
variants a burden test is trying to count. And the permutation control has to
actually permute: if a cached assignment carried its own labels through, every
permutation would re-test the observed data and the null would collapse onto
the observation.
"""

import numpy as np
import pandas as pd
import pytest

from domain_burden.burden import (
    _bh_fdr,
    assign_domains,
    burden_table,
    permutation_null,
)


@pytest.fixture
def domains():
    return pd.DataFrame(
        [
            {"gene": "G1", "domain": "D1", "cdd_id": "1", "start": 10, "end": 20},
            {"gene": "G1", "domain": "D2", "cdd_id": "2", "start": 50, "end": 60},
        ]
    )


def variants(positions, significances, gene="G1"):
    """Build a minimal variant frame with the columns assign_domains requires.

    variation_id must be unique per row: it is the key permuted labels are
    re-joined on, so duplicate ids would fan out into extra rows on the merge.
    """
    return pd.DataFrame(
        {
            "variation_id": np.arange(len(positions)),
            "gene": gene,
            "position": positions,
            "significance": significances,
            "transcript": "NM_1.1",
        }
    )


class TestAssignDomains:
    def test_boundaries_are_inclusive(self, domains):
        v = variants([9, 10, 20, 21], ["pathogenic"] * 4)
        got = assign_domains(v, domains)
        inside = got.loc[got.domain.notna(), "position"].tolist()
        assert inside == [10, 20], "start and end residues belong to the domain"

    def test_position_between_domains_is_outside(self, domains):
        got = assign_domains(variants([35], ["benign"]), domains)
        assert got.domain.isna().all()

    def test_variant_in_second_domain_assigned(self, domains):
        got = assign_domains(variants([55], ["pathogenic"]), domains)
        assert got.domain.dropna().tolist() == ["D2"]

    def test_gene_not_in_domain_table_yields_no_assignment(self, domains):
        got = assign_domains(variants([15], ["pathogenic"], gene="OTHER"), domains)
        assert got.domain.isna().all()

    def test_overlapping_domains_both_receive_the_variant(self):
        doms = pd.DataFrame(
            [
                {"gene": "G1", "domain": "A", "cdd_id": "1", "start": 10, "end": 40},
                {"gene": "G1", "domain": "B", "cdd_id": "2", "start": 30, "end": 60},
            ]
        )
        got = assign_domains(variants([35], ["pathogenic"]), doms)
        assert sorted(got.domain.dropna()) == ["A", "B"]


class TestBurdenTable:
    def test_perfect_enrichment_has_finite_odds_ratio(self, domains):
        # 20 pathogenic inside D1, 20 benign outside. Without a continuity
        # correction the odds ratio is infinite and cannot be plotted.
        v = variants(
            list(range(10, 20)) + list(range(10, 20)) + list(range(70, 90)),
            ["pathogenic"] * 20 + ["benign"] * 20,
        )
        out = burden_table(v, domains, min_variants=5)
        row = out[out.domain == "D1"].iloc[0]
        assert np.isfinite(row.odds_ratio)
        assert row.odds_ratio > 1

    def test_no_enrichment_gives_odds_ratio_near_one(self, domains):
        rng = np.random.default_rng(0)
        pos = rng.integers(1, 100, 400)
        sig = ["pathogenic", "benign"] * 200
        out = burden_table(variants(pos, sig), domains, min_variants=5)
        assert (out.p_value > 0.05).all()

    def test_domains_below_min_variants_are_not_tested(self, domains):
        # min_variants counts both classes inside the domain: D1 gets 2, D2
        # gets 3, so a threshold of 3 keeps only D2.
        v = variants([11, 12, 55, 56, 57],
                     ["pathogenic", "benign", "pathogenic", "benign", "pathogenic"])
        out = burden_table(v, domains, min_variants=3)
        assert set(out.domain) == {"D2"}

    def test_counts_are_internally_consistent(self, domains):
        v = variants(
            list(range(10, 21)) + list(range(70, 81)),
            ["pathogenic"] * 11 + ["benign"] * 11,
        )
        out = burden_table(v, domains, min_variants=5).iloc[0]
        total = (
            out.in_domain_pathogenic
            + out.in_domain_benign
            + out.outside_pathogenic
            + out.outside_benign
        )
        assert total == out.gene_population
        assert out.n_in_domain == out.in_domain_pathogenic + out.in_domain_benign

    def test_q_values_are_monotone_in_p(self, domains):
        rng = np.random.default_rng(1)
        doms = pd.DataFrame(
            [
                {"gene": "G1", "domain": f"D{i}", "cdd_id": str(i),
                 "start": i * 20, "end": i * 20 + 15}
                for i in range(1, 12)
            ]
        )
        pos = rng.integers(1, 240, 2000)
        sig = rng.choice(["pathogenic", "benign"], 2000).tolist()
        out = burden_table(variants(pos, sig), doms, min_variants=5)
        out = out.sort_values("p_value")
        assert (out.q_value.diff().dropna() >= -1e-12).all()
        assert (out.q_value <= 1.0).all()


class TestBHFDR:
    def test_known_values(self):
        p = np.array([0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205])
        q = _bh_fdr(p)
        assert q[0] == pytest.approx(0.008, abs=1e-9)
        assert (np.diff(q) >= -1e-12).all()

    def test_all_ones_stay_one(self):
        assert (_bh_fdr(np.ones(5)) == 1.0).all()

    def test_single_value_unchanged(self):
        assert _bh_fdr(np.array([0.03]))[0] == pytest.approx(0.03)


class TestPermutationNull:
    def test_shuffling_destroys_the_signal(self, domains):
        # Every pathogenic variant inside D1, every benign outside it.
        v = variants(
            list(range(10, 21)) + list(range(70, 81)),
            ["pathogenic"] * 11 + ["benign"] * 11,
        )
        out = permutation_null(v, domains, n_permutations=50, min_variants=5, seed=0)
        assert out["observed_significant_domains"] >= 1
        assert out["null_mean"] < out["observed_significant_domains"]

    def test_cached_assignment_does_not_leak_observed_labels(self, domains):
        # The refactor that made permutation fast caches the variant-to-domain
        # assignment. If the cached frame's own labels were used instead of the
        # permuted ones, every draw would reproduce the observation and the
        # null would have zero variance. This asserts it does not.
        v = variants(
            list(range(10, 21)) + list(range(70, 81)),
            ["pathogenic"] * 11 + ["benign"] * 11,
        )
        # The leak signature is a *degenerate* null: if the cached labels were
        # used, every draw would reproduce the observation exactly, so the null
        # mean would equal the observed count and the spread would be zero.
        # (null_max alone is not the right assertion — with a small synthetic
        # gene an occasional permutation legitimately reaches significance.)
        out = permutation_null(v, domains, n_permutations=60, min_variants=5, seed=0)
        assert out["null_mean"] < out["observed_significant_domains"]
        assert out["null_median"] < out["observed_significant_domains"]
        assert 0 < out["empirical_p"] <= 1.0

    def test_reproducible_under_seed(self, domains):
        v = variants(
            list(range(10, 21)) + list(range(70, 81)),
            ["pathogenic"] * 11 + ["benign"] * 11,
        )
        kw = dict(n_permutations=30, min_variants=5)
        assert permutation_null(v, domains, seed=7, **kw) == permutation_null(
            v, domains, seed=7, **kw
        )

    def test_p_value_has_add_one_floor(self, domains):
        v = variants(
            list(range(10, 21)) + list(range(70, 81)),
            ["pathogenic"] * 11 + ["benign"] * 11,
        )
        out = permutation_null(v, domains, n_permutations=99, min_variants=5, seed=0)
        assert out["empirical_p"] >= 1 / 100
