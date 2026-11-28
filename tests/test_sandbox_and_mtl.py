"""Tests for BranchingSandbox M_sb, MTL_f Oracles, Proposition 1 Witness, and BDD Compiler."""

from __future__ import annotations

import random
import unittest
from pathlib import Path

from proacttrace.bdd_compiler import compile_bdd_file
from proacttrace.mtl_oracle import (
    MTLParameters,
    MTLTrace,
    MTLTraceEvent,
    constructive_witness_schedule,
    evaluate_phi_fresh,
    evaluate_phi_proact,
)
from proacttrace.sandbox import BranchingSandbox
from proacttrace.synthetic_corpus import generate_synthetic_trace


class TestSandboxAndMTL(unittest.TestCase):
    def test_sandbox_snap_restore_exact_round_trip(self) -> None:
        tr = generate_synthetic_trace(
            trace_index=1,
            project_id="PROJ_01",
            private_entity_id="ENT_01",
            workflow_category="Engineering issue triage",
            base_time=1000.0,
            seed=7,
        )
        sb = BranchingSandbox(tr)
        sb.step_next_exogenous()
        sb.step_next_exogenous()
        snap = sb.snap("checkpoint_1")
        hash_before = sb.state.state_hash()

        # Mutate state along Policy A
        sb.execute_tool("agent_a", "act", action_event_id="EV_TEST", latency=10.0)
        self.assertNotEqual(sb.state.state_hash(), hash_before)

        # Restore must recover bit-identical world state w_t
        sb.restore(snap)
        self.assertEqual(sb.state.state_hash(), hash_before)

    def test_mtl_window_consistency_validation(self) -> None:
        with self.assertRaises(ValueError):
            MTLParameters(delta_sla=300.0, delta_look=200.0)  # violates delta_look >= delta_sla
        with self.assertRaises(ValueError):
            MTLParameters(delta_cool=0.0)  # violates delta_cool > 0

    def test_phi_fresh_detects_post_sync_stale_citation_only(self) -> None:
        params = MTLParameters(delta_sync=100.0, delta_sla=100.0, delta_look=120.0, delta_cool=200.0, delta_mute=500.0)
        # Citation inside grace window passes
        tr_ok = MTLTrace(
            trace_id="fresh_ok",
            events=[
                MTLTraceEvent(timestamp=10.0, mutations=[("D1", 1, 2)]),
                MTLTraceEvent(timestamp=90.0, citations=[("D1", 1)]),   # within Delta_sync=100
                MTLTraceEvent(timestamp=150.0, citations=[("D1", 2)]),  # cites new v2
                MTLTraceEvent(timestamp=400.0),
            ],
        )
        self.assertTrue(evaluate_phi_fresh(tr_ok, params).satisfied)

        # Citation after grace window fails
        tr_bad = MTLTrace(
            trace_id="fresh_bad",
            events=[
                MTLTraceEvent(timestamp=10.0, mutations=[("D1", 1, 2)]),
                MTLTraceEvent(timestamp=150.0, citations=[("D1", 1)]),  # > 10 + 100
                MTLTraceEvent(timestamp=400.0),
            ],
        )
        v_bad = evaluate_phi_fresh(tr_bad, params)
        self.assertFalse(v_bad.satisfied)
        self.assertEqual(v_bad.stale_citations, 1)

    def test_proposition_1_constructive_realizability_witness(self) -> None:
        """Verify Proposition 1 across 50 randomized exogenous Need/Dismiss sequences."""
        params = MTLParameters(delta_sync=120.0, delta_sla=300.0, delta_look=360.0, delta_cool=600.0, delta_mute=1800.0)
        rng = random.Random(2026)
        for trial in range(50):
            t = 0.0
            events = []
            for _ in range(30):
                t += rng.uniform(20.0, 250.0)
                needs = [e for e in ("e1", "e2") if rng.random() < 0.35]
                dismissals = [e for e in ("e1", "e2") if rng.random() < 0.15]
                events.append(MTLTraceEvent(timestamp=t, needs=needs, dismissals=dismissals))
            exo = MTLTrace(trace_id=f"prop1_{trial}", events=events)
            witness = constructive_witness_schedule(exo, params)
            verdict = evaluate_phi_proact(witness, params)
            self.assertTrue(
                verdict.satisfied,
                f"Proposition 1 witness pi_imm failed on trial {trial}: {verdict.violations}",
            )

    def test_bdd_feature_compilation(self) -> None:
        features_dir = Path(__file__).resolve().parents[1] / "features"
        m_fresh = compile_bdd_file(features_dir / "version_freshness.feature")
        m_proact = compile_bdd_file(features_dir / "proactivity_silence.feature")
        self.assertEqual(len(m_fresh), 1)
        self.assertEqual(m_fresh[0].formula_type, "phi_fresh")
        self.assertEqual(len(m_proact), 1)
        self.assertEqual(m_proact[0].formula_type, "phi_proact")


if __name__ == "__main__":
    unittest.main()
