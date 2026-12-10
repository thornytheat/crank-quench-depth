"""Tests for quench_wal_store SQLite WAL ledger, optimistic locking, retraction, and rollback."""

from __future__ import annotations

import hashlib
from pathlib import Path
import tempfile
import unittest

from crank_quench_depth.coil_shard_merge.contracts import ShardFenceError
from crank_quench_depth.crack_risk_gate.contracts import CrackHoldRecord, GateSpecVersionError
from crank_quench_depth.hardness_verifier.service import generate_synthetic_crank_scans
from crank_quench_depth.inductor_grad_acc.contracts import InductorModelState, StaleSpecVersionError
from crank_quench_depth.pipeline import QuenchAlignmentEngine
from crank_quench_depth.quench_wal_store import (
    IdempotencyConflictError,
    InvalidRollbackTargetError,
    LedgerError,
    OptimisticLockError,
    QuenchWalStoreService,
    RetractedBatchReplayError,
)


def _hot_raw_records(crankshaft_id: str, seed: int, spec_version: int) -> list:
    """Synthetic lot with one overheat/gradient-shock journal that the gate must quarantine."""
    rows = [r.to_dict() for r in generate_synthetic_crank_scans(4, crankshaft_id, 1_700_000_500_000, seed=seed, spec_version=spec_version)]
    rows[0]["pyro_temp_c"] = 1100.0
    rows[0]["thermal_grad_c_mm"] = 500.0
    return rows


def _digest(ver: int, depth: float) -> dict:
    return {
        "spec_version": ver,
        "total_active": 4,
        "total_weight": 4.0,
        "global_mean_depth_mm": depth,
        "global_mean_pyro_c": 920.0,
        "zone_means_mm": {"Z1": depth},
        "parity_sha256": hashlib.sha256(f"{ver}:{depth}".encode()).hexdigest(),
    }


class TestQuenchWalStore(unittest.TestCase):
    def test_file_backed_wal_mode_enabled_and_initial_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = str(Path(tmp) / "quench_ledger.sqlite3")
            store = QuenchWalStoreService(db_path=db_path)
            try:
                self.assertEqual(store.journal_mode, "wal")
                cp = store.get_active_checkpoint()
                self.assertEqual(cp.spec_version, 1)
                self.assertEqual(cp.event_kind, "init")
            finally:
                store.close()

    def test_idempotent_batch_key_replay_and_payload_conflict(self) -> None:
        store = QuenchWalStoreService(":memory:")
        try:
            sha_a = hashlib.sha256(b"payload-a").hexdigest()
            sha_b = hashlib.sha256(b"payload-b").hexdigest()
            r1 = store.commit_batch(
                batch_key="k-001",
                payload_sha256=sha_a,
                expected_spec_version=1,
                crankshaft_id="CRANK-1",
                active_count=4,
                model_state=InductorModelState(spec_version=1, step_count=1),
                shard_digest=_digest(1, 6.22),
                fragment_payload={"recs": 4},
            )
            self.assertFalse(r1.idempotent_replay)
            self.assertEqual(r1.spec_version, 2)

            r2 = store.commit_batch(
                batch_key="k-001",
                payload_sha256=sha_a,
                expected_spec_version=1,
                crankshaft_id="CRANK-1",
                active_count=4,
                model_state=InductorModelState(spec_version=1, step_count=1),
                shard_digest=_digest(1, 6.22),
                fragment_payload={"recs": 4},
            )
            self.assertTrue(r2.idempotent_replay)
            self.assertEqual(r2.spec_version, 2)

            with self.assertRaises(IdempotencyConflictError):
                store.commit_batch(
                    batch_key="k-001",
                    payload_sha256=sha_b,
                    expected_spec_version=2,
                    crankshaft_id="CRANK-1",
                    active_count=4,
                    model_state=InductorModelState(spec_version=2),
                    shard_digest=_digest(2, 6.99),
                    fragment_payload={"recs": 4},
                )
        finally:
            store.close()

    def test_optimistic_lock_rejects_stale_expected_version(self) -> None:
        store = QuenchWalStoreService(":memory:")
        try:
            store.commit_batch(
                batch_key="k-1",
                payload_sha256="aaa",
                expected_spec_version=1,
                crankshaft_id="CRANK-1",
                active_count=2,
                model_state=InductorModelState(spec_version=1, step_count=1),
                shard_digest=_digest(1, 6.1),
                fragment_payload={},
            )
            with self.assertRaises(OptimisticLockError):
                store.commit_batch(
                    batch_key="k-2",
                    payload_sha256="bbb",
                    expected_spec_version=1,
                    crankshaft_id="CRANK-1",
                    active_count=2,
                    model_state=InductorModelState(spec_version=1, step_count=1),
                    shard_digest=_digest(1, 6.2),
                    fragment_payload={},
                )
        finally:
            store.close()

    def test_crack_holds_persisted_and_superseded_on_retract(self) -> None:
        store = QuenchWalStoreService(":memory:")
        try:
            hold = CrackHoldRecord(
                record_id="HOT-1",
                crankshaft_id="CRANK-1",
                throw_id=4,
                coil_zone="Z4",
                spec_version=1,
                pyro_temp_c=1090.0,
                thermal_grad_c_mm=470.0,
                stress_score=9.2,
                stress_prob=0.9999,
                reason="overheat_pyro_limit",
            )
            r = store.commit_batch(
                batch_key="hot-batch",
                payload_sha256="hot-sha",
                expected_spec_version=1,
                crankshaft_id="CRANK-1",
                active_count=3,
                model_state=InductorModelState(spec_version=1, step_count=1),
                shard_digest=_digest(1, 6.2),
                fragment_payload={},
                holds=[hold],
            )
            self.assertEqual(r.holds_recorded, 1)
            self.assertEqual(len(store.list_crack_holds(active_only=True)), 1)

            ret = store.retract_commit(
                batch_key="hot-batch",
                expected_spec_version=r.spec_version,
                recomputed_model=InductorModelState(spec_version=r.spec_version),
                recomputed_digest=_digest(r.spec_version, 0.0),
            )
            self.assertFalse(ret.already_retracted)
            self.assertEqual(ret.new_spec_version, 3)
            self.assertEqual(len(store.list_crack_holds(active_only=True)), 0)
            self.assertEqual(len(store.list_crack_holds(active_only=False)), 1)
        finally:
            store.close()

    def test_rollback_creates_monotonic_fence_and_invalidates_later_commits(self) -> None:
        store = QuenchWalStoreService(":memory:")
        try:
            m1 = InductorModelState(spec_version=1, step_count=1, weights=(0.4, -0.1, 0.5, 0.2), bias_mm=6.15)
            r1 = store.commit_batch("b1", "sha1", 1, "C1", 3, m1, _digest(1, 6.15), {})
            m2 = InductorModelState(spec_version=2, step_count=2, weights=(0.9, -0.5, 0.8, 0.4), bias_mm=7.00)
            r2 = store.commit_batch("b2", "sha2", r1.spec_version, "C1", 3, m2, _digest(2, 7.00), {})

            rb = store.rollback_to_version(target_version=r1.spec_version, expected_spec_version=r2.spec_version)
            self.assertEqual(rb.new_spec_version, 4)
            self.assertEqual(rb.invalidated_batch_keys, ("b2",))
            active = store.get_active_checkpoint()
            self.assertEqual(active.spec_version, 4)
            self.assertEqual(active.model_state.bias_mm, 6.15)
            self.assertEqual(active.model_state.step_count, 1)
        finally:
            store.close()

    def test_rollback_and_retraction_isolate_stale_accumulators(self) -> None:
        cutoff = 1_700_000_500_000
        engine = QuenchAlignmentEngine(db_path=":memory:")
        try:
            lot1 = generate_synthetic_crank_scans(count=6, crankshaft_id="ISO-1", cycle_cutoff_ms=cutoff, seed=11, spec_version=1)
            res1 = engine.commit_batch("lot-1", lot1, cycle_cutoff_ms=cutoff, expected_spec_version=1)
            v2 = int(res1["spec_version"])
            self.assertEqual(v2, 2)

            lot2 = generate_synthetic_crank_scans(count=6, crankshaft_id="ISO-2", cycle_cutoff_ms=cutoff, seed=22, spec_version=2)
            res2 = engine.commit_batch("lot-2", lot2, cycle_cutoff_ms=cutoff, expected_spec_version=2)
            v3 = int(res2["spec_version"])
            self.assertEqual(v3, 3)

            # Roll back from v3 to v2 -> monotonic fence becomes v4
            rb = engine.rollback_spec(target_version=2, expected_spec_version=3)
            self.assertEqual(rb["new_spec_version"], 4)
            self.assertEqual(rb["invalidated_batch_keys"], ["lot-2"])

            # Verify all 3 downstream stateful services reject stale spec_version=2 or 3
            stale_frag = engine.merger_service.build_fragment_from_records("stale-f", lot2, spec_version=2)
            with self.assertRaises(ShardFenceError):
                engine.merger_service.merge_fragment(stale_frag)

            norm_bundle = engine._normalizer.transform(lot2)  # samples carry spec_version=2
            with self.assertRaises(StaleSpecVersionError):
                engine.accumulator_service.accumulate_samples(norm_bundle.samples, spec_version=2)
            with self.assertRaises(GateSpecVersionError):
                engine.gate_service.evaluate(norm_bundle.samples, batch_spec_version=2)

            # Retracting lot-1 at v4 succeeds and advances to v5 cleanly
            ret = engine.retract_batch("lot-1", expected_spec_version=4)
            self.assertEqual(ret["new_spec_version"], 5)
            self.assertEqual(engine.merger_service.snapshot().total_active, 0)
        finally:
            engine.close()

    def test_unknown_retract_or_rollback_target_raises_ledger_error(self) -> None:
        store = QuenchWalStoreService(":memory:")
        try:
            with self.assertRaises(LedgerError):
                store.retract_commit("missing", 1, InductorModelState(), _digest(1, 0.0))
            with self.assertRaises(InvalidRollbackTargetError):
                store.rollback_to_version(target_version=99, expected_spec_version=1)
        finally:
            store.close()

    # --------------------------------------------------------------- regression: retraction cleanup

    def test_retraction_restores_clean_model_and_digest_baseline(self) -> None:
        cutoff = 1_700_000_500_000
        baseline = QuenchAlignmentEngine(db_path=":memory:")
        try:
            baseline.commit_batch("lot-a", generate_synthetic_crank_scans(5, "LOT-A", cutoff, seed=1, spec_version=1), cutoff, expected_spec_version=1)
            clean_cp = baseline.wal_store.get_active_checkpoint()
        finally:
            baseline.close()

        engine = QuenchAlignmentEngine(db_path=":memory:")
        try:
            engine.commit_batch("lot-a", generate_synthetic_crank_scans(5, "LOT-A", cutoff, seed=1, spec_version=1), cutoff, expected_spec_version=1)
            engine.commit_batch("lot-b", generate_synthetic_crank_scans(5, "LOT-B", cutoff, seed=2, spec_version=2), cutoff, expected_spec_version=2)
            result = engine.retract_batch("lot-b", expected_spec_version=3)
            self.assertEqual(result["new_spec_version"], 4)

            retracted_cp = engine.wal_store.get_active_checkpoint()
            # Weights must drop the retracted batch's gradient contribution entirely.
            self.assertEqual(retracted_cp.model_state.step_count, clean_cp.model_state.step_count)
            self.assertEqual(retracted_cp.model_state.weights, clean_cp.model_state.weights)
            self.assertEqual(retracted_cp.model_state.bias_mm, clean_cp.model_state.bias_mm)
            # Shard reduction must match the never-committed batch baseline.
            self.assertEqual(retracted_cp.shard_digest["total_active"], clean_cp.shard_digest["total_active"])
            self.assertEqual(retracted_cp.shard_digest["global_mean_depth_mm"], clean_cp.shard_digest["global_mean_depth_mm"])
            self.assertEqual(retracted_cp.shard_digest["zone_means_mm"], clean_cp.shard_digest["zone_means_mm"])

            # Live services agree with the checkpoint.
            self.assertEqual(engine.accumulator_service.model_state.weights, clean_cp.model_state.weights)
            self.assertEqual(engine.merger_service.snapshot().digest.total_active, clean_cp.shard_digest["total_active"])
        finally:
            engine.close()

    def test_crack_holds_return_to_clean_baseline_after_retract_and_rollback(self) -> None:
        cutoff = 1_700_000_500_000
        engine = QuenchAlignmentEngine(db_path=":memory:")
        try:
            engine.commit_batch("good-a", generate_synthetic_crank_scans(4, "GOOD-A", cutoff, seed=1, spec_version=1), cutoff, expected_spec_version=1)
            actor = engine.commit_raw_batch("hot-b", _hot_raw_records("HOT-B", 2, 2), cutoff, expected_spec_version=2)
            self.assertEqual(actor["crack_gate"]["quarantined_count"], 1)
            self.assertEqual([h["batch_key"] for h in engine.wal_store.list_crack_holds(active_only=True)], ["hot-b"])

            # Retracting the offending batch clears its live crack alert.
            ret = engine.retract_batch("hot-b", expected_spec_version=3)
            self.assertEqual(ret["new_spec_version"], 4)
            self.assertEqual(engine.wal_store.list_crack_holds(active_only=True), ())
            self.assertEqual(len(engine.wal_store.list_crack_holds(active_only=False)), 1)
        finally:
            engine.close()

        engine = QuenchAlignmentEngine(db_path=":memory:")
        try:
            engine.commit_batch("good-a", generate_synthetic_crank_scans(4, "GOOD-A", cutoff, seed=1, spec_version=1), cutoff, expected_spec_version=1)
            engine.commit_raw_batch("hot-b", _hot_raw_records("HOT-B", 2, 2), cutoff, expected_spec_version=2)
            engine.commit_batch("good-c", generate_synthetic_crank_scans(4, "GOOD-C", cutoff, seed=3, spec_version=3), cutoff, expected_spec_version=3)
            self.assertEqual([h["batch_key"] for h in engine.wal_store.list_crack_holds(active_only=True)], ["hot-b"])

            rolled = engine.rollback_spec(target_version=2, expected_spec_version=4)
            self.assertEqual(rolled["new_spec_version"], 5)
            self.assertEqual(sorted(rolled["invalidated_batch_keys"]), ["good-c", "hot-b"])
            # Rolled-back hot batch must not leave an active alert behind.
            self.assertEqual(engine.wal_store.list_crack_holds(active_only=True), ())
            self.assertEqual(engine.merger_service.snapshot().total_active, 4)
        finally:
            engine.close()

    # ------------------------------------------------------------------- regression: stale replays

    def test_retracted_batch_replay_is_rejected(self) -> None:
        cutoff = 1_700_000_500_000
        engine = QuenchAlignmentEngine(db_path=":memory:")
        try:
            engine.commit_batch("lot-a", generate_synthetic_crank_scans(4, "LOT-A", cutoff, seed=1, spec_version=1), cutoff, expected_spec_version=1)
            engine.commit_batch("lot-b", generate_synthetic_crank_scans(4, "LOT-B", cutoff, seed=2, spec_version=2), cutoff, expected_spec_version=2)
            engine.retract_batch("lot-b", expected_spec_version=3)

            with self.assertRaises(RetractedBatchReplayError):
                engine.commit_batch(
                    "lot-b", generate_synthetic_crank_scans(4, "LOT-B", cutoff, seed=2, spec_version=2),
                    cutoff, expected_spec_version=4,
                )
            # Payload conflict on a live batch still surfaces as idempotency conflict.
            with self.assertRaises(IdempotencyConflictError):
                engine.commit_batch(
                    "lot-a", generate_synthetic_crank_scans(4, "LOT-A", cutoff, seed=99, spec_version=4),
                    cutoff, expected_spec_version=4,
                )
        finally:
            engine.close()

    def test_rollback_rejects_self_future_and_discarded_branch_targets(self) -> None:
        cutoff = 1_700_000_500_000
        engine = QuenchAlignmentEngine(db_path=":memory:")
        try:
            engine.commit_batch("lot-a", generate_synthetic_crank_scans(4, "LOT-A", cutoff, seed=1, spec_version=1), cutoff, expected_spec_version=1)
            engine.commit_batch("lot-b", generate_synthetic_crank_scans(4, "LOT-B", cutoff, seed=2, spec_version=2), cutoff, expected_spec_version=2)
            engine.commit_batch("lot-c", generate_synthetic_crank_scans(4, "LOT-C", cutoff, seed=3, spec_version=3), cutoff, expected_spec_version=3)

            with self.assertRaises(InvalidRollbackTargetError):
                engine.rollback_spec(target_version=4, expected_spec_version=4)  # self
            with self.assertRaises(InvalidRollbackTargetError):
                engine.rollback_spec(target_version=99, expected_spec_version=4)  # future/unknown

            # Fork off v2, discarding the v3..v4 branch.
            engine.rollback_spec(target_version=2, expected_spec_version=4)
            engine.commit_batch("lot-d", generate_synthetic_crank_scans(4, "LOT-D", cutoff, seed=4, spec_version=5), cutoff, expected_spec_version=5)

            for discarded in (3, 4):
                with self.assertRaises(InvalidRollbackTargetError):
                    engine.rollback_spec(target_version=discarded, expected_spec_version=6)
            # A clean checkpoint on the current lineage remains a valid target.
            ok = engine.rollback_spec(target_version=5, expected_spec_version=6)
            self.assertEqual(ok["new_spec_version"], 7)
            self.assertEqual(ok["invalidated_batch_keys"], ["lot-d"])
        finally:
            engine.close()

    def test_rollback_rejects_checkpoint_contaminated_by_retraction(self) -> None:
        cutoff = 1_700_000_500_000
        engine = QuenchAlignmentEngine(db_path=":memory:")
        try:
            engine.commit_batch("lot-a", generate_synthetic_crank_scans(4, "LOT-A", cutoff, seed=1, spec_version=1), cutoff, expected_spec_version=1)
            engine.commit_batch("lot-b", generate_synthetic_crank_scans(4, "LOT-B", cutoff, seed=2, spec_version=2), cutoff, expected_spec_version=2)
            engine.retract_batch("lot-b", expected_spec_version=3)  # v4 is clean = A only
            engine.commit_batch("lot-c", generate_synthetic_crank_scans(4, "LOT-C", cutoff, seed=3, spec_version=4), cutoff, expected_spec_version=4)  # v5

            # v3 (A+B) is an ancestor, but its stored model still embeds the retracted B gradient.
            with self.assertRaises(InvalidRollbackTargetError):
                engine.rollback_spec(target_version=3, expected_spec_version=5)
            # Rolling back to the clean retraction checkpoint (v4) is allowed.
            ok = engine.rollback_spec(target_version=4, expected_spec_version=5)
            self.assertEqual(ok["new_spec_version"], 6)
            self.assertEqual(ok["invalidated_batch_keys"], ["lot-c"])
        finally:
            engine.close()


if __name__ == "__main__":
    unittest.main()
