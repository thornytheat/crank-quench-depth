"""Tests for hardness_verifier multi-topology parity suite, fault replay, and memory scaling."""

from __future__ import annotations

import statistics
import time
import unittest

from crank_quench_depth.hardness_verifier import (
    HardnessVerifierService,
    generate_synthetic_crank_scans,
)
from crank_quench_depth.pipeline import QuenchAlignmentEngine


class TestHardnessVerifier(unittest.TestCase):
    def test_six_topology_parity_suite_passes_within_tolerance(self) -> None:
        cutoff = 1_700_000_500_000
        records = generate_synthetic_crank_scans(count=30, cycle_cutoff_ms=cutoff, seed=9813)
        verifier = HardnessVerifierService()
        report = verifier.verify_topology_parity(records, cycle_cutoff_ms=cutoff, tolerance=1e-12)
        self.assertTrue(report.passed)
        self.assertEqual(len(report.runs), 6)
        self.assertLessEqual(report.max_observed_drift, 1e-12)
        shas = {r.parity_sha256 for r in report.runs}
        self.assertEqual(len(shas), 1)

    def test_fault_replay_verifies_retraction_and_rollback_fencing(self) -> None:
        verifier = HardnessVerifierService()
        report = verifier.run_fault_replay()
        self.assertTrue(report.passed)
        self.assertLessEqual(report.retraction_drift_mm, 1e-12)
        self.assertTrue(report.retraction_digest_match)
        self.assertTrue(report.stale_shard_rejected)
        self.assertTrue(report.stale_grad_rejected)
        self.assertTrue(report.stale_gate_rejected)
        self.assertTrue(report.wal_optimistic_lock_rejected)
        self.assertEqual(report.post_rollback_spec_version, 3)

    def test_linear_memory_probe_bounded_growth(self) -> None:
        verifier = HardnessVerifierService()
        report = verifier.probe_linear_memory(sizes=(40, 120, 360), allowed_growth_ratio=2.5)
        self.assertTrue(report.passed)
        self.assertEqual(len(report.points), 3)
        self.assertLessEqual(report.max_growth_ratio, 2.5)
        self.assertTrue(all(pt.peak_bytes > 0 for pt in report.points))

    def test_synthetic_generator_is_deterministic_by_seed(self) -> None:
        r1 = generate_synthetic_crank_scans(count=12, seed=1234)
        r2 = generate_synthetic_crank_scans(count=12, seed=1234)
        self.assertEqual(r1, r2)

    def test_parity_report_serialization_contains_all_topologies(self) -> None:
        cutoff = 1_700_000_500_000
        records = generate_synthetic_crank_scans(count=12, cycle_cutoff_ms=cutoff, seed=55)
        report = HardnessVerifierService().verify_topology_parity(records, cycle_cutoff_ms=cutoff)
        as_dict = report.to_dict()
        names = [r["topology"] for r in as_dict["runs"]]
        self.assertEqual(
            names,
            ["full_batch", "single_item", "micro_batch", "shuffled", "multi_coil_sharded", "padded_with_noise"],
        )

    def test_memory_probe_single_point_ratio_is_unity(self) -> None:
        report = HardnessVerifierService().probe_linear_memory(sizes=(40,))
        self.assertTrue(report.passed)
        self.assertEqual(report.max_growth_ratio, 1.0)

    def test_commit_latency_stays_bounded_as_ledger_history_grows(self) -> None:
        """Live commits must fold incrementally, not replay the whole ledger each time."""
        cutoff = 1_700_000_500_000

        def tail_latency(batch_count: int) -> float:
            engine = QuenchAlignmentEngine(db_path=":memory:")
            samples = []
            try:
                for b in range(batch_count):
                    ver = engine.active_spec_version
                    recs = generate_synthetic_crank_scans(40, f"HIST-{b}", cutoff, seed=b, spec_version=ver)
                    t0 = time.perf_counter()
                    engine.commit_batch(f"h-{b}", recs, cutoff, expected_spec_version=ver, micro_batch_size=20)
                    samples.append(time.perf_counter() - t0)
            finally:
                engine.close()
            return statistics.mean(samples[-10:])

        short = tail_latency(30)
        long = tail_latency(120)
        # Quadratic re-reduction would make the 4x-longer history ~16x slower; linear stays ~1x.
        self.assertLess(long, short * 4.0 + 0.05)

    def test_large_scan_backlog_retraction_and_rollback_stay_bounded(self) -> None:
        """Retraction/rollback over a large ledger must remain linear and memory-bounded."""
        cutoff = 1_700_000_500_000
        engine = QuenchAlignmentEngine(db_path=":memory:")
        try:
            for b in range(40):
                ver = engine.active_spec_version
                recs = generate_synthetic_crank_scans(120, f"BIG-{b}", cutoff, seed=b, spec_version=ver)
                engine.commit_batch(f"big-{b}", recs, cutoff, expected_spec_version=ver, micro_batch_size=30)

            t0 = time.perf_counter()
            ret = engine.retract_batch("big-20", expected_spec_version=engine.active_spec_version)
            retract_ms = (time.perf_counter() - t0) * 1000.0
            self.assertEqual(ret["new_spec_version"], 42)
            self.assertLess(retract_ms, 3000.0)

            t0 = time.perf_counter()
            rb = engine.rollback_spec(target_version=2, expected_spec_version=engine.active_spec_version)
            rollback_ms = (time.perf_counter() - t0) * 1000.0
            self.assertLess(rollback_ms, 3000.0)
            self.assertEqual(engine.merger_service.snapshot().total_active, 120)
            self.assertEqual(len(rb["invalidated_batch_keys"]), 38)
        finally:
            engine.close()


if __name__ == "__main__":
    unittest.main()
