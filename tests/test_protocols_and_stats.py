"""Tests for Dual Anti-Leakage Protocols, Fleiss' Kappa, and Statistical Rigor."""

from __future__ import annotations

import unittest

from proacttrace.annotation import compute_agreement_breakdown, fleiss_kappa
from proacttrace.protocols import (
    split_naive_random,
    split_protocol_i_chrono_filtered,
    split_protocol_ii_disjoint,
)
from proacttrace.stats import (
    holm_bonferroni_adjust,
    paired_bootstrap_ci,
    wilcoxon_signed_rank_pvalue,
)
from proacttrace.synthetic_corpus import generate_synthetic_corpus


class TestProtocolsAndStats(unittest.TestCase):
    def test_protocol_i_and_ii_anti_leakage_invariants(self) -> None:
        corpus = generate_synthetic_corpus(num_traces=30, num_projects=10, seed=2026)

        p1 = split_protocol_i_chrono_filtered(corpus, train_ratio=0.65)
        self.assertTrue(p1.chronologically_ordered)
        self.assertEqual(len(p1.overlap_projects), 0)
        self.assertEqual(len(p1.overlap_private_entities), 0)
        self.assertGreater(len(p1.test_all), 0)
        self.assertGreater(len(p1.test_scored), 0)
        self.assertLessEqual(len(p1.test_scored), len(p1.test_all))

        p2 = split_protocol_ii_disjoint(corpus, train_ratio=0.65, seed=2026)
        self.assertEqual(len(p2.overlap_projects), 0)
        self.assertEqual(len(p2.overlap_private_entities), 0)
        self.assertGreater(len(p2.train), 0)
        self.assertGreater(len(p2.test_scored), 0)

        p_rand = split_naive_random(corpus, train_ratio=0.65, seed=2026)
        self.assertFalse(p_rand.chronologically_ordered)

    def test_fleiss_kappa_bounds_and_perfect_agreement(self) -> None:
        perfect = [[1, 1, 1], [0, 0, 0], [1, 1, 1], [0, 0, 0]]
        self.assertAlmostEqual(fleiss_kappa(perfect, num_categories=2), 1.0, places=6)

        corpus = generate_synthetic_corpus(num_traces=12, seed=42)
        breakdown = compute_agreement_breakdown(corpus)
        self.assertTrue(any(row.workflow_category == "Overall Corpus" for row in breakdown))

    def test_statistical_tests_and_holm_bonferroni(self) -> None:
        a = [80.0, 82.0, 79.0, 85.0, 81.0, 84.0, 83.0, 86.0, 78.0, 82.0]
        b = [65.0, 68.0, 64.0, 70.0, 66.0, 69.0, 67.0, 71.0, 63.0, 66.0]
        ci = paired_bootstrap_ci(a, b, num_resamples=1000, seed=42)
        self.assertGreater(ci.ci_low, 0.0)
        p_raw = wilcoxon_signed_rank_pvalue(a, b)
        self.assertLess(p_raw, 0.01)

        adj = holm_bonferroni_adjust([0.001, 0.02, 0.04, 0.50])
        self.assertAlmostEqual(adj[0], 0.004, places=6)
        self.assertAlmostEqual(adj[1], 0.06, places=6)
        self.assertAlmostEqual(adj[2], 0.08, places=6)
        self.assertAlmostEqual(adj[3], 0.50, places=6)


if __name__ == "__main__":
    unittest.main()
