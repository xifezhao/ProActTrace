"""Tests for Attributed Temporal Hypergraph, 4-stage Psi, Algorithm 1, and Linkage Audit."""

from __future__ import annotations

import unittest

from proacttrace.anonymizer import (
    AnonymizationConfig,
    AnonymizationOperator,
    WorkspacePseudonymizer,
    naive_text_redaction,
    scrub_pii_and_secrets,
)
from proacttrace.hypergraph import TemporalHypergraph
from proacttrace.linkage_audit import (
    calibrate_predicate_disagreement,
    compute_js_divergence,
    compute_wasserstein_1,
    hungarian_min_cost_assignment,
    simulate_linkage_risk,
)
from proacttrace.synthetic_corpus import generate_synthetic_corpus, generate_synthetic_trace


class TestHypergraphAndAnonymizer(unittest.TestCase):
    def test_synthetic_trace_causal_order_and_serialization(self) -> None:
        tr = generate_synthetic_trace(
            trace_index=0,
            project_id="PROJ_00",
            private_entity_id="ENT_00",
            workflow_category="Cross-team specification evolution",
            base_time=1000.0,
            seed=123,
            high_churn=True,
        )
        self.assertTrue(tr.verify_causal_order())
        self.assertGreater(len(tr.induced_pairwise_edges()), 0)
        # Round-trip JSON dict serialization
        reloaded = TemporalHypergraph.from_dict(tr.to_dict())
        self.assertEqual(reloaded.trace_id, tr.trace_id)
        self.assertEqual(len(reloaded.nodes), len(tr.nodes))
        self.assertTrue(reloaded.verify_causal_order())

    def test_stage1_pii_and_secret_scrubbing(self) -> None:
        raw = "Contact alice@corp.io key sk-abcdefghijkl1234 at https://int.corp/doc ip 10.0.1.22"
        clean = scrub_pii_and_secrets(raw)
        self.assertNotIn("alice@corp.io", clean)
        self.assertNotIn("sk-abcdefghijkl1234", clean)
        self.assertNotIn("https://int.corp/doc", clean)
        self.assertNotIn("10.0.1.22", clean)

    def test_stage2_key_wipe_and_monotone_numeric(self) -> None:
        pseudo = WorkspacePseudonymizer(seed=7, length_match=True)
        a = pseudo.transform_numeric(10.0)
        b = pseudo.transform_numeric(25.0)
        self.assertLess(a, b)
        pseudo.wipe_key()
        with self.assertRaises(RuntimeError):
            pseudo.pseudonymize_id("DOC", "DOC_1")

    def test_four_stage_anonymizer_preserves_causal_order_and_budget(self) -> None:
        corpus = generate_synthetic_corpus(num_traces=6, seed=42)
        op = AnonymizationOperator(AnonymizationConfig(k=2, eps_struct=0.15, seed=42))
        for i, tr in enumerate(corpus):
            res = op.apply(tr, seed=42 + i)
            self.assertTrue(res.causal_order_preserved)
            self.assertLessEqual(res.d_edit, 0.15 + 1e-9)
            self.assertLessEqual(res.edits_used, res.edit_budget)

    def test_hungarian_exact_assignment(self) -> None:
        cost = [
            [4.0, 1.0, 3.0],
            [2.0, 0.0, 5.0],
            [3.0, 2.0, 2.0],
        ]
        assign = hungarian_min_cost_assignment(cost)
        total = sum(cost[r][assign[r]] for r in range(3))
        self.assertAlmostEqual(total, 5.0, places=6)

    def test_linkage_and_distributional_fidelity_audit(self) -> None:
        corpus = generate_synthetic_corpus(num_traces=6, seed=99)
        op_full = AnonymizationOperator(AnonymizationConfig(k=2, eps_struct=0.12, length_match=True, seed=99))
        anon_full = [op_full.apply(tr, seed=99 + i).anon_trace for i, tr in enumerate(corpus)]
        naive = [naive_text_redaction(tr, seed=99 + i) for i, tr in enumerate(corpus)]

        raw_pairs = [p for tr in corpus for p in tr.workload_pairs()]
        full_pairs = [p for tr in anon_full for p in tr.workload_pairs()]
        naive_pairs = [p for tr in naive for p in tr.workload_pairs()]

        js_full = compute_js_divergence(raw_pairs, full_pairs)
        js_naive = compute_js_divergence(raw_pairs, naive_pairs)
        w1_full = compute_wasserstein_1(raw_pairs, full_pairs)
        self.assertLess(js_full, js_naive)
        self.assertGreaterEqual(w1_full, 0.0)

        dis_rate, per_tr = calibrate_predicate_disagreement(corpus, anon_full)
        self.assertGreaterEqual(dis_rate, 0.0)
        self.assertLessEqual(dis_rate, 1.0)
        self.assertEqual(len(per_tr), len(corpus))

        link = simulate_linkage_risk(
            corpus[0],
            lambda raw_t, s: op_full.apply(raw_t, seed=s).anon_trace,
            num_trials=4,
            seed=99,
        )
        self.assertGreaterEqual(link.max_risk, 0.0)
        self.assertLessEqual(link.max_risk, 1.0)


if __name__ == "__main__":
    unittest.main()
