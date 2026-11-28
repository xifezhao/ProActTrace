"""Kick-the-tires integration test across all ProActTrace experiment pipelines."""

from __future__ import annotations

import unittest

from experiments.run_benchmark import run_main_benchmark
from experiments.run_privacy_audit import run_privacy_audit
from experiments.run_rq1_staleness import run_rq1_staleness
from experiments.run_rq2_frontier import run_rq2_frontier
from experiments.run_rq3_leakage import run_rq3_leakage
from experiments.run_rq4_judge_audit import run_rq4_judge_audit
from experiments.run_sensitivity import run_sensitivity_and_stat_tests


class TestEndToEndPipelines(unittest.TestCase):
    def test_all_experiment_runners_execute_cleanly(self) -> None:
        audit = run_privacy_audit(num_traces=8, num_trials=3, boot_resamples=100)
        self.assertEqual(len(audit["panel_a_linkage"]), 7)
        self.assertIn("psi_full", audit["panel_c_distributional"])

        bench = run_main_benchmark(num_traces=12, num_seeds=1)
        self.assertTrue(bench["corpus_stats"]["protocol_ii_zero_overlap"])
        self.assertIn("Prop.-Reason-1", bench["protocol_ii_disjoint"])

        rq1 = run_rq1_staleness(num_traces=12, boot_resamples=100)
        self.assertIn("paired_tests", rq1)

        rq2 = run_rq2_frontier(num_traces=12, boot_resamples=100)
        self.assertEqual(len(rq2["curves"]["Prop.-Reason-1"]), 3)

        rq3 = run_rq3_leakage(num_traces=12, boot_resamples=100)
        self.assertEqual(len(rq3["regimes"]), 4)

        rq4 = run_rq4_judge_audit(num_trajectories=10)
        self.assertEqual(len(rq4["rows"]), 4)
        # MTL_f explicit monitor must achieve 100% F1 / 0% false-pass on explicit violations
        explicit_row = [r for r in rq4["rows"] if r["evaluator"] == "MTL_f (explicit)"][0]
        self.assertEqual(explicit_row["false_pass_pct"], 0.0)

        sens = run_sensitivity_and_stat_tests(num_traces=12, boot_resamples=100)
        self.assertGreater(len(sens["stat_tests_holm_bonferroni"]), 0)


if __name__ == "__main__":
    unittest.main()
