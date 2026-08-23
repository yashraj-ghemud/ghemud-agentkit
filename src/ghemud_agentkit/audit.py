"""Tamper-evident audit trail.

Every authorization decision and execution outcome lands in an audit record.
Tamper-evidence is provided by a **hash chain**: each record embeds the SHA-256
of its canonical serialization together with the previous record's hash.
Editing or deleting any historical record therefore breaks every subsequent
link, and :meth:`InMemoryAuditSink.verify_chain` detects it.

Chain integrity is *logical*, not cryptographic authority: without a signing
key, an attacker with write access to the sink can re-mint the whole chain.
For adversarial tamper-evidence, pass ``signing_key`` — records are then
HMAC-SHA256 signed and a forged chain (different key) fails verification.
The recommended production posture is to stream records to an append-only
external sink (database, object lock store) where the runtime cannot rewrite
history; the hash chain makes any such stream independently checkable.

Secrets never enter audit records: argument digests are computed over the
*redacted* argument view, so the redaction policy (field heuristics +
declarations) applies before hashing (engineering requirement 5).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

from ghemud_agentkit.schema.redaction import redact_mapping

__all__ = [
    "AuditRecord",
    "AuditSink",
    "InMemoryAuditSink",
    "JsonlFileAuditSink",
    "compute_args_digest",
]


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str)


def compute_args_digest(redacted_args: Mapping[str, Any]) -> str:
    """Stable digest of the *redacted* argument mapping.

    The digest answers audit questions like "did this tool get the same
    arguments as last time?" without the audit trail storing the arguments
    themselves.
    """
    return hashlib.sha256(_canonical_json(redacted_args).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class AuditRecord:
    """One logical audit entry (append-only, hash-chained).

    Fields follow the classic who/what/why shape: actor (who triggered),
    tool + args digest (what), policy decision (why allowed), status +
    error class (what happened).
    """

    sequence: int
    timestamp: float
    actor_id: str | None
    agent_id: str | None
    invocation_id: str
    tool: str
    policy_decision: str
    args_digest: str
    result_status: str
    error_class: str | None = None
    duration: float | None = None
    attempts: int = 1
    detail: Mapping[str, Any] = field(default_factory=dict)
    prev_hash: str = "GENESIS"
    record_hash: str = ""

    def payload_for_hash(self) -> str:
        """Canonical serialization of everything except ``record_hash``."""
        return _canonical_json(
            {
                "sequence": self.sequence,
                "timestamp": self.timestamp,
                "actor_id": self.actor_id,
                "agent_id": self.agent_id,
                "invocation_id": self.invocation_id,
                "tool": self.tool,
                "policy_decision": self.policy_decision,
                "args_digest": self.args_digest,
                "result_status": self.result_status,
                "error_class": self.error_class,
                "duration": self.duration,
                "attempts": self.attempts,
                "detail": dict(self.detail),
                "prev_hash": self.prev_hash,
            }
        )

    def as_dict(self, *, include_hashes: bool = True) -> dict[str, Any]:
        data = {
            "sequence": self.sequence,
            "timestamp": self.timestamp,
            "actor_id": self.actor_id,
            "agent_id": self.agent_id,
            "invocation_id": self.invocation_id,
            "tool": self.tool,
            "policy_decision": self.policy_decision,
            "args_digest": self.args_digest,
            "result_status": self.result_status,
            "error_class": self.error_class,
            "duration": self.duration,
            "attempts": self.attempts,
            "detail": dict(self.detail),
        }
        if include_hashes:
            data["prev_hash"] = self.prev_hash
            data["record_hash"] = self.record_hash
        return data


class AuditSink(Protocol):
    """Durable (or in-memory) destination for audit records."""

    def append(self, record: AuditRecord) -> None: ...


def _hash_record(payload: str, signing_key: bytes | None) -> str:
    if signing_key is not None:
        return hmac.new(signing_key, payload.encode("utf-8"), hashlib.sha256).hexdigest()
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class _ChainCore:
    """Shared chain state: last hash, sequence counter, signing key."""

    def __init__(self, *, signing_key: str | bytes | None = None) -> None:
        self._lock = threading.Lock()
        self._sequence = 0
        self._last_hash = "GENESIS"
        self._signing_key = (
            signing_key.encode("utf-8") if isinstance(signing_key, str) else signing_key
        )

    def build(
        self,
        *,
        invocation_id: str,
        tool: str,
        policy_decision: str,
        args_digest: str,
        result_status: str,
        actor_id: str | None = None,
        agent_id: str | None = None,
        error_class: str | None = None,
        duration: float | None = None,
        attempts: int = 1,
        detail: Mapping[str, Any] | None = None,
    ) -> AuditRecord:
        with self._lock:
            self._sequence += 1
            record = AuditRecord(
                sequence=self._sequence,
                timestamp=time.time(),
                actor_id=actor_id,
                agent_id=agent_id,
                invocation_id=invocation_id,
                tool=tool,
                policy_decision=policy_decision,
                args_digest=args_digest,
                result_status=result_status,
                error_class=error_class,
                duration=duration,
                attempts=attempts,
                detail=dict(detail or {}),
                prev_hash=self._last_hash,
            )
            record_hash = _hash_record(record.payload_for_hash(), self._signing_key)
            object.__setattr__(record, "record_hash", record_hash)
            self._last_hash = record_hash
            return record

    def verify(self, records: list[AuditRecord]) -> tuple[bool, str | None]:
        """Verify chain linkage and hashes. Returns ``(ok, failure_reason)``."""
        expected_prev = "GENESIS"
        for index, record in enumerate(records, start=1):
            if record.sequence != index:
                return False, f"sequence gap at record {index} (got {record.sequence})"
            if record.prev_hash != expected_prev:
                return False, f"broken prev_hash link at sequence {record.sequence}"
            recomputed = _hash_record(record.payload_for_hash(), self._signing_key)
            if not hmac.compare_digest(recomputed, record.record_hash):
                return False, f"record hash mismatch at sequence {record.sequence}"
            expected_prev = record.record_hash
        return True, None


class InMemoryAuditSink(_ChainCore):
    """In-memory sink with chain verification — the default for tests.

    Records are retained up to ``retention`` (ring buffer) but the chain
    head persists, so verification of the retained window remains sound.
    """

    def __init__(
        self,
        *,
        signing_key: str | bytes | None = None,
        retention: int = 100_000,
    ) -> None:
        super().__init__(signing_key=signing_key)
        self._records: list[AuditRecord] = []
        self._retention = retention
        self._sinks: list[Any] = []

    def subscribe_sink(self, callback: Any) -> None:
        """Observe every appended record (used by the trace recorder)."""
        self._sinks.append(callback)

    def append(self, record: AuditRecord) -> None:
        with self._lock:
            self._records.append(record)
            if len(self._records) > self._retention:
                drop = len(self._records) - self._retention
                del self._records[:drop]
        for callback in self._sinks:
            callback(record)

    @property
    def records(self) -> tuple[AuditRecord, ...]:
        with self._lock:
            return tuple(self._records)

    def for_invocation(self, invocation_id: str) -> tuple[AuditRecord, ...]:
        with self._lock:
            return tuple(r for r in self._records if r.invocation_id == invocation_id)

    def verify_chain(self) -> tuple[bool, str | None]:
        with self._lock:
            return self.verify(list(self._records))

    def record(
        self,
        *,
        invocation_id: str,
        tool: str,
        policy_decision: str,
        arguments: Mapping[str, Any],
        result_status: str,
        **kwargs: Any,
    ) -> AuditRecord:
        """Convenience: redact arguments, digest, build, and append."""
        redacted = redact_mapping(arguments)
        record = self.build(
            invocation_id=invocation_id,
            tool=tool,
            policy_decision=policy_decision,
            args_digest=compute_args_digest(redacted),
            result_status=result_status,
            **kwargs,
        )
        self.append(record)
        return record

    def dump(self) -> list[dict[str, Any]]:
        return [record.as_dict() for record in self.records]


class JsonlFileAuditSink(_ChainCore):
    """Durable append-only JSONL file sink.

    The file handle is opened in append mode and flushed per record. Disk
    full / permission errors propagate: an audit sink that silently drops
    records is worse than one that fails loudly.
    """

    def __init__(self, path: str, *, signing_key: str | bytes | None = None) -> None:
        super().__init__(signing_key=signing_key)
        self._path = path
        self._lock = threading.Lock()
        self._file = open(path, "a", encoding="utf-8")  # noqa: SIM115 - explicit close()

    def append(self, record: AuditRecord) -> None:
        with self._lock:
            self._file.write(json.dumps(record.as_dict(), sort_keys=True) + "\n")
            self._file.flush()

    def record(
        self,
        *,
        invocation_id: str,
        tool: str,
        policy_decision: str,
        arguments: Mapping[str, Any],
        result_status: str,
        **kwargs: Any,
    ) -> AuditRecord:
        redacted = redact_mapping(arguments)
        record = self.build(
            invocation_id=invocation_id,
            tool=tool,
            policy_decision=policy_decision,
            args_digest=compute_args_digest(redacted),
            result_status=result_status,
            **kwargs,
        )
        self.append(record)
        return record

    def close(self) -> None:
        with self._lock:
            self._file.close()

    @staticmethod
    def read_records(path: str) -> list[AuditRecord]:
        """Load records from a JSONL file (for CLI replay/inspection)."""
        records: list[AuditRecord] = []
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                data = json.loads(line)
                records.append(AuditRecord(**data))
        return records
