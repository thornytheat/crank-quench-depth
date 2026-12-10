"""End-to-end orchestration engine coordinating intake, normalization, gating, merge, gradients, and WAL."""

from __future__ import annotations

import hashlib
import json
from typing import Dict, Mapping, Sequence, Tuple

from crank_quench_depth.case_depth_norm.contracts import NormConfig
from crank_quench_depth.case_depth_norm.service import CaseDepthNormalizerService
from crank_quench_depth.coil_shard_merge.service import CoilShardMergeService
from crank_quench_depth.crack_risk_gate.contracts import CrackGateConfig
from crank_quench_depth.crack_risk_gate.service import CrackRiskGateService
from crank_quench_depth.inductor_grad_acc.contracts import AccumulatorConfig, InductorModelState
from crank_quench_depth.inductor_grad_acc.service import InductorGradAccumulatorService
from crank_quench_depth.journal_scan_in.contracts import JournalScanRecord, ScanWindowPolicy
from crank_quench_depth.journal_scan_in.service import JournalScanIntakeService, parse_scan_records
from crank_quench_depth.quench_wal_store.contracts import (
    InvalidRollbackTargetError,
    LedgerError,
    OptimisticLockError,
    QuenchSpecCheckpoint,
)
from crank_quench_depth.quench_wal_store.service import QuenchWalStoreService


def _canonical_payload_digest(batch_key: str, cycle_cutoff_ms: int, records: Sequence[JournalScanRecord]) -> str:
    payload = {"batch_key": batch_key, "cycle_cutoff_ms": cycle_cutoff_ms, "records": [r.to_dict() for r in records]}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _round_model(model: InductorModelState) -> InductorModelState:
    """Reproduce the 12-decimal JSON round-trip applied to every persisted checkpoint model."""
    return InductorModelState(
        model.spec_version,
        model.step_count,
        tuple(round(w, 12) for w in model.weights),
        round(model.bias_mm, 12),
    )


class QuenchAlignmentEngine:
    """Stateful marine crankshaft quench alignment service backed by SQLite WAL."""

    def __init__(
        self,
        db_path: str = ":memory:",
        norm_config: NormConfig | None = None,
        acc_config: AccumulatorConfig | None = None,
        gate_config: CrackGateConfig | None = None,
    ) -> None:
        self._store = QuenchWalStoreService(db_path=db_path)
        self._acc_config = acc_config or AccumulatorConfig()
        active_cp = self._store.get_active_checkpoint()
        self._normalizer = CaseDepthNormalizerService(norm_config or NormConfig())
        self._gate = CrackRiskGateService(gate_config or CrackGateConfig(), active_spec_version=active_cp.spec_version)
        self._merger = CoilShardMergeService(active_spec_version=active_cp.spec_version)
        self._accumulator = InductorGradAccumulatorService(self._acc_config, active_cp.model_state)
        self._rebuild_merger_from_ledger()

    def close(self) -> None:
        self._store.close()

    @property
    def active_spec_version(self) -> int:
        return self._store.get_active_checkpoint().spec_version

    @property
    def gate_service(self) -> CrackRiskGateService:
        return self._gate

    @property
    def merger_service(self) -> CoilShardMergeService:
        return self._merger

    @property
    def accumulator_service(self) -> InductorGradAccumulatorService:
        return self._accumulator

    @property
    def wal_store(self) -> QuenchWalStoreService:
        return self._store

    # ------------------------------------------------------------------ ledger replay helpers

    def _populate_merger(self, merger: CoilShardMergeService, spec_ver: int) -> None:
        for commit in self._store.list_commits(include_retracted=False):
            raw_rows = commit.fragment_payload.get("active_records", [])
            overrides = commit.fragment_payload.get("weight_overrides", {})
            if isinstance(raw_rows, list) and raw_rows:
                frag = merger.build_fragment_from_records(
                    commit.batch_key, parse_scan_records(raw_rows), spec_ver,
                    overrides if isinstance(overrides, Mapping) else None,
                )
                merger.merge_fragment(frag)

    def _rebuild_merger_from_ledger(self) -> None:
        active_ver = self.active_spec_version
        self._merger.advance_spec_version(active_ver, reset_state=True)
        self._populate_merger(self._merger, active_ver)

    def _replay_active_state(
        self,
        spec_version: int,
        max_commit_version: int | None = None,
    ) -> Tuple[CoilShardMergeService, InductorModelState]:
        """Recompute shard + model state from the ledger as if only currently-active batches existed.

        The replay walks surviving commits in monotonic version order, re-normalizes each stored
        active-record fragment, folds it into a fresh canonical merger and applies one gradient step
        per batch exactly as the original commit did.  Model parameters are rounded to the persisted
        12-decimal precision between batches so untouched history replays bit-for-bit.
        """
        merger = CoilShardMergeService(active_spec_version=spec_version)
        model = InductorModelState()
        for commit in self._store.iter_commits(include_retracted=False):
            if max_commit_version is not None and commit.spec_version > max_commit_version:
                continue
            raw_rows = commit.fragment_payload.get("active_records", [])
            if not isinstance(raw_rows, list) or not raw_rows:
                continue
            overrides = commit.fragment_payload.get("weight_overrides", {})
            overrides_map = overrides if isinstance(overrides, Mapping) else None
            bundle = self._normalizer.transform(parse_scan_records(raw_rows))
            samples = bundle.samples
            merger.merge_fragment(merger.build_fragment_from_samples(commit.batch_key, samples, spec_version, overrides_map))
            if not samples:
                continue
            sample_ver = samples[0].spec_version
            step_acc = InductorGradAccumulatorService(
                self._acc_config,
                InductorModelState(sample_ver, model.step_count, model.weights, model.bias_mm),
            )
            step_acc.accumulate_samples(samples, spec_version=sample_ver, weight_overrides=overrides_map)
            step_res = step_acc.apply_step(expected_spec_version=sample_ver)
            model = _round_model(step_res.updated_model)
        return merger, InductorModelState(spec_version, model.step_count, model.weights, model.bias_mm)

    def _install_replayed_state(self, merger: CoilShardMergeService, model: InductorModelState, new_ver: int) -> None:
        merger.advance_spec_version(new_ver, reset_state=False)
        self._merger = merger
        self._accumulator = InductorGradAccumulatorService(
            self._acc_config, InductorModelState(new_ver, model.step_count, model.weights, model.bias_mm)
        )
        self._gate.sync_spec_version(new_ver)

    def _clean_anchor_version(self, max_below: int) -> int:
        """Largest checkpoint at or below ``max_below`` whose stored model is a clean prefix state.

        A checkpoint is contaminated once any batch committed at or before it has since been retracted.
        Only checkpoints strictly older than the earliest retracted commit are guaranteed to reflect the
        surviving history, so the anchor is the newest such checkpoint (init at v1 always qualifies).
        """
        retracted_min = self._store.earliest_retracted_version()
        candidates = [
            ver
            for ver in self._store.list_checkpoint_versions()
            if ver <= max_below and (retracted_min is None or ver < retracted_min)
        ]
        return max(candidates) if candidates else 1

    def _replay_model_after(self, base_model: InductorModelState, anchor_version: int, spec_version: int, skip_batch_key: str) -> InductorModelState:
        """Rebuild the model from a clean anchor, reapplying surviving gradient steps.

        Batches at or before the anchor are already reflected in ``base_model``.  Surviving batches
        after it are replayed in version order, skipping the batch being retracted (still marked
        committed until the retraction transaction commits) and any already-retracted history.
        """
        model = InductorModelState(spec_version, base_model.step_count, base_model.weights, base_model.bias_mm)
        for commit in self._store.iter_commits(include_retracted=False, min_version=anchor_version):
            if commit.spec_version <= anchor_version or commit.batch_key == skip_batch_key:
                continue
            raw_rows = commit.fragment_payload.get("active_records", [])
            if not isinstance(raw_rows, list) or not raw_rows:
                continue
            overrides = commit.fragment_payload.get("weight_overrides", {})
            overrides_map = overrides if isinstance(overrides, Mapping) else None
            samples = self._normalizer.transform(parse_scan_records(raw_rows)).samples
            if not samples:
                continue
            sample_ver = samples[0].spec_version
            step_acc = InductorGradAccumulatorService(
                self._acc_config, InductorModelState(sample_ver, model.step_count, model.weights, model.bias_mm)
            )
            step_acc.accumulate_samples(samples, spec_version=sample_ver, weight_overrides=overrides_map)
            model = _round_model(step_acc.apply_step(expected_spec_version=sample_ver).updated_model)
        return InductorModelState(spec_version, model.step_count, model.weights, model.bias_mm)

    def _checkpoint_matches_replay(
        self, checkpoint: QuenchSpecCheckpoint, merger: CoilShardMergeService, model: InductorModelState,
        tolerance: float = 1e-9,
    ) -> bool:
        """True when a stored checkpoint still equals the canonical state of the surviving batches.

        Parity SHA digests embed the spec version present at write time, so the comparison is done on
        the version-independent semantic reduction (counts, weights, means and model parameters).
        """
        digest = merger.snapshot().digest
        stored = checkpoint.shard_digest
        stored_model = checkpoint.model_state
        if stored_model.step_count != model.step_count:
            return False
        if any(abs(a - b) > tolerance for a, b in zip(stored_model.weights, model.weights)):
            return False
        if abs(stored_model.bias_mm - model.bias_mm) > tolerance:
            return False
        if int(stored.get("total_active", -1)) != digest.total_active:
            return False
        if abs(float(stored.get("total_weight", 0.0)) - digest.total_weight) > tolerance:
            return False
        if abs(float(stored.get("global_mean_depth_mm", 0.0)) - digest.global_mean_depth_mm) > tolerance:
            return False
        if abs(float(stored.get("global_mean_pyro_c", 0.0)) - digest.global_mean_pyro_c) > tolerance:
            return False
        stored_means = stored.get("zone_means_mm", {})
        if not isinstance(stored_means, Mapping):
            return False
        if set(stored_means.keys()) != set(digest.zone_means_mm.keys()):
            return False
        return all(abs(float(stored_means[z]) - digest.zone_means_mm[z]) <= tolerance for z in digest.zone_means_mm)

    # ------------------------------------------------------------------ public operations

    def commit_raw_batch(
        self,
        batch_key: str,
        raw_records: Sequence[Mapping[str, object]],
        cycle_cutoff_ms: int,
        expected_spec_version: int | None = None,
        micro_batch_size: int | None = None,
        note: str = "",
    ) -> Dict[str, object]:
        """Parse raw telemetry dicts and execute full commit pipeline."""
        return self.commit_batch(batch_key, parse_scan_records(raw_records), cycle_cutoff_ms, expected_spec_version, micro_batch_size, note)

    def commit_batch(
        self,
        batch_key: str,
        records: Sequence[JournalScanRecord],
        cycle_cutoff_ms: int,
        expected_spec_version: int | None = None,
        micro_batch_size: int | None = None,
        note: str = "",
    ) -> Dict[str, object]:
        """Run causal intake, normalization, crack gating, shard merge, grad step, and WAL commit."""
        current_cp = self._store.get_active_checkpoint()
        expected_ver = current_cp.spec_version if expected_spec_version is None else expected_spec_version
        payload_digest = _canonical_payload_digest(batch_key, cycle_cutoff_ms, records)

        existing = self._store.get_commit(batch_key)
        if existing is not None:
            # Only live batches may be replay-attested; retracted batches are rejected by the store.
            receipt = self._store.commit_batch(
                batch_key, payload_digest, expected_ver, existing.crankshaft_id,
                existing.active_count, current_cp.model_state, current_cp.shard_digest, existing.fragment_payload,
            )
            return {
                "batch_key": receipt.batch_key, "spec_version": receipt.spec_version,
                "idempotent_replay": receipt.idempotent_replay, "active_count": receipt.active_count,
                "holds_recorded": receipt.holds_recorded, "checkpoint": receipt.checkpoint.to_dict(),
            }

        if expected_ver != current_cp.spec_version:
            raise OptimisticLockError(f"expected spec_version {expected_ver} != active {current_cp.spec_version}")

        scan_batch = JournalScanIntakeService(ScanWindowPolicy(cycle_cutoff_ms=cycle_cutoff_ms)).ingest(records)
        norm_bundle = self._normalizer.transform(scan_batch.active_records)
        gate_out = self._gate.evaluate(norm_bundle.samples, batch_spec_version=expected_ver)

        # Preview the merged shard digest without mutating the live merger, then compute the gradient
        # step on a throw-away accumulator so a rejected WAL write cannot corrupt in-memory state.
        fragment = self._merger.build_fragment_from_samples(
            batch_key, norm_bundle.samples, expected_ver, gate_out.weight_overrides
        )
        merged_state = self._merger.preview_merge(fragment)

        staged_acc = InductorGradAccumulatorService(self._acc_config, current_cp.model_state)
        step_size = micro_batch_size if (micro_batch_size and micro_batch_size > 0) else max(1, len(norm_bundle.samples))
        for start in range(0, len(norm_bundle.samples), step_size):
            staged_acc.accumulate_samples(norm_bundle.samples[start : start + step_size], expected_ver, gate_out.weight_overrides)
        grad_res = staged_acc.apply_step(expected_spec_version=expected_ver)

        frag_payload = {
            "active_records": [r.to_dict() for r in scan_batch.active_records],
            "weight_overrides": gate_out.weight_overrides,
            "cycle_cutoff_ms": cycle_cutoff_ms,
        }
        receipt = self._store.commit_batch(
            batch_key, payload_digest, expected_ver, scan_batch.crankshaft_id, scan_batch.active_count,
            grad_res.updated_model, merged_state.digest, frag_payload, gate_out.holds, note,
        )

        # Fold the new fragment into live downstream state incrementally (O(1) amortized, no replay).
        new_ver = receipt.spec_version
        self._gate.sync_spec_version(new_ver)
        self._merger.advance_spec_version(new_ver, reset_state=False)
        self._merger.merge_fragment(
            self._merger.build_fragment_from_samples(batch_key, norm_bundle.samples, new_ver, gate_out.weight_overrides)
        )
        self._accumulator = InductorGradAccumulatorService(self._acc_config, receipt.checkpoint.model_state)

        return {
            "batch_key": receipt.batch_key, "spec_version": receipt.spec_version,
            "idempotent_replay": receipt.idempotent_replay, "active_count": scan_batch.active_count,
            "dropped": scan_batch.dropped.as_dict(), "stats": norm_bundle.stats.summary_dict(),
            "crack_gate": gate_out.summary_dict(),
            "grad_step": {
                "step_count": grad_res.step_count, "mean_loss": round(grad_res.mean_loss, 12),
                "raw_grad_norm": round(grad_res.raw_grad_norm, 12), "clipped_grad_norm": round(grad_res.clipped_grad_norm, 12),
                "was_clipped": grad_res.was_clipped, "applied_lr": round(grad_res.applied_lr, 12),
            },
            "checkpoint": receipt.checkpoint.to_dict(),
        }

    def retract_batch(self, batch_key: str, expected_spec_version: int | None = None, note: str = "") -> Dict[str, object]:
        """Retract a committed late journal batch and cancel its contribution across shards, model and holds."""
        current_cp = self._store.get_active_checkpoint()
        expected_ver = current_cp.spec_version if expected_spec_version is None else expected_spec_version
        if expected_ver != current_cp.spec_version:
            raise OptimisticLockError(f"expected spec_version {expected_ver} != active {current_cp.spec_version}")

        existing = self._store.get_commit(batch_key)
        if existing is None:
            raise LedgerError(f"cannot retract unknown batch_key '{batch_key}'")

        if existing.status == "retracted":
            # Idempotent re-retraction: no new fence version, no downstream rewind.
            receipt = self._store.retract_commit(
                batch_key, expected_ver, current_cp.model_state, current_cp.shard_digest, note
            )
            return {
                "batch_key": receipt.batch_key, "previous_spec_version": receipt.previous_spec_version,
                "new_spec_version": receipt.new_spec_version, "already_retracted": receipt.already_retracted,
                "checkpoint": receipt.checkpoint.to_dict(),
            }

        # Cancel the batch's shard contribution on a copy of the live merger (exact compensated
        # subtraction) and reapply only the gradient steps that were committed after it.  The clean
        # baseline is computed *before* persisting so the retraction checkpoint is bias-free.
        working_merger = CoilShardMergeService(active_spec_version=current_cp.spec_version)
        working_merger.adopt_state(self._merger)
        working_merger.retract_fragment(batch_key)

        anchor_ver = self._clean_anchor_version(int(existing.spec_version) - 1)
        anchor_cp = self._store.get_checkpoint(anchor_ver)
        base_model = anchor_cp.model_state if anchor_cp is not None else InductorModelState()
        clean_model = self._replay_model_after(base_model, anchor_ver, current_cp.spec_version, batch_key)

        receipt = self._store.retract_commit(
            batch_key, expected_ver, clean_model, working_merger.snapshot().digest, note
        )
        self._install_replayed_state(working_merger, clean_model, receipt.new_spec_version)
        return {
            "batch_key": receipt.batch_key, "previous_spec_version": receipt.previous_spec_version,
            "new_spec_version": receipt.new_spec_version, "already_retracted": receipt.already_retracted,
            "checkpoint": receipt.checkpoint.to_dict(),
        }

    def rollback_spec(self, target_version: int, expected_spec_version: int | None = None, reason: str = "operator spec rollback") -> Dict[str, object]:
        """Roll back to a prior checkpoint and fence out stale downstream accumulators.

        The target must be a strictly older checkpoint on the currently-effective lineage whose stored
        state still matches a replay of the surviving batches.  Discarded branches, self/future targets
        and checkpoints contaminated by previously retracted batches are rejected.
        """
        current_cp = self._store.get_active_checkpoint()
        expected_ver = current_cp.spec_version if expected_spec_version is None else expected_spec_version
        if expected_ver != current_cp.spec_version:
            raise OptimisticLockError(f"expected spec_version {expected_ver} != active {current_cp.spec_version}")

        target_cp = self._store.get_checkpoint(target_version)
        if target_cp is None:
            raise InvalidRollbackTargetError(f"target rollback spec_version {target_version} does not exist")
        if target_version < 1 or target_version >= current_cp.spec_version:
            raise InvalidRollbackTargetError(
                f"target rollback spec_version {target_version} must be a strict ancestor of active {current_cp.spec_version}"
            )

        target_lineage = set(self._store.checkpoint_lineage(current_cp.spec_version))
        if target_version not in target_lineage:
            raise InvalidRollbackTargetError(
                f"target rollback spec_version {target_version} is not on the active lineage of {current_cp.spec_version}"
            )

        replayed_merger, replayed_model = self._replay_active_state(target_version, max_commit_version=target_version)
        if not self._checkpoint_matches_replay(target_cp, replayed_merger, replayed_model):
            raise InvalidRollbackTargetError(
                f"target rollback spec_version {target_version} does not match the surviving active batch state"
            )

        receipt = self._store.rollback_to_version(
            target_version, expected_ver, reason,
            recomputed_model=replayed_model, recomputed_digest=replayed_merger.snapshot().digest,
        )
        self._install_replayed_state(replayed_merger, replayed_model, receipt.new_spec_version)
        return {
            "rolled_back_from": receipt.rolled_back_from, "restored_from_version": receipt.restored_from_version,
            "new_spec_version": receipt.new_spec_version, "invalidated_batch_keys": list(receipt.invalidated_batch_keys),
            "checkpoint": receipt.checkpoint.to_dict() if receipt.checkpoint else None,
        }

    def get_specs_overview(self) -> Dict[str, object]:
        """Return active spec checkpoint, version history, commit log, and active crack holds."""
        active = self._store.get_active_checkpoint()
        merged = self._merger.snapshot()
        return {
            "active_spec_version": active.spec_version, "journal_mode": self._store.journal_mode,
            "active_checkpoint": active.to_dict(),
            "live_shard_zones": {z: b.to_dict() for z, b in sorted(merged.zones.items())},
            "checkpoints": [cp.to_dict() for cp in self._store.list_checkpoints()],
            "commits": [c.to_dict() for c in self._store.list_commits(include_retracted=True)],
            "active_crack_holds": list(self._store.list_crack_holds(active_only=True)),
        }
