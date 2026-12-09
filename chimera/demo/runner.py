"""`DemoRunner`: section 8.1's state machine, and nothing that decides anything.

Section 8 chose a new production-shaped runner over evolving `tools/paper_run.py`,
which stays untouched as the generator of `artifacts/paper_smoke`.

The runner owns sequencing and evidence. It owns no arithmetic: sizing is the
rule's, execution is `HedgedPosition`'s, permission is `RiskEngine`'s, and cash
is `CarryLedger`'s. What it guarantees is the ORDER those happen in, and that
every one of them is written down.

Three orderings are load-bearing and are asserted by tests rather than trusted:

**State files, then the log record, then `last_record_hash`** (section 9.3). A
crash between the first and the second leaves a position with no record, which
is recoverable by reading the stores; a crash the other way round would leave a
record claiming a position that was never taken, which is not.

**The perpetual leg before the spot leg**, which is `HedgedPosition`'s and is
simply not overridden here.

**A veto skips EXECUTION and RECONCILIATION and goes forward to PERSISTENCE.**
Section 8.1's RISK_CHECK row says "veto -> log, back to PERSISTENCE"; PERSISTENCE
comes *after* RISK_CHECK in the same tick, so "back to" is a wording slip for
"forward to, skipping the two states between". Recorded here rather than
silently interpreted.

**No host clock is read on the decision path.** Every decision instant comes
from `RunnerClock`, which is advanced only by observed record instants, so a
replay of the same files produces the same records -- which is what section
10's byte comparison rests on. Wall time is confined to telemetry and to R1-f's
READY gate, and the runner chooses neither clock: the emitter is injected
(R1-e), and `check_feed` is handed the operational instant by the service loop.
That instant decides only whether the feed is stale; it is never written down.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal, DecimalException, InvalidOperation
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from chimera.carry.hedge import (
    PERP,
    SPOT,
    HedgedPosition,
    HedgeState,
    ValuationUnknown,
    valuation_mark,
)
from chimera.carry.ledger import CarryLedger, LoadOutcome
from chimera.demo.clock import RunnerClock, no_authoritative_time
from chimera.demo.config import DemoConfig
from chimera.demo import emergency
from chimera.demo.decision_log import (
    LOG_DIR_NAME,
    ChainVerification,
    DecisionLog,
    RecordKind,
    iso_minute,
    recover_tail,
    verify_log,
)
from chimera.demo.feed import (
    PERP_MARKET,
    SETTLEMENT_INSTANT_FIELD,
    FeedCursor,
    FeedNotReady,
    MarketState,
    fresh_through_ns,
    plain_json,
    settlement_from_row,
)
from chimera.demo.inspection import DemoInspection, store_exposure
from chimera.demo.risk_continuity import (
    RISK_CONTINUITY_SEALED_FIELD,
    RISK_HASH_POLICY,
    RiskContinuity,
    RiskContinuityFault,
    assess_risk_continuity,
    risk_state_hash,
)
from chimera.demo.risk_wiring import (
    is_equity_reconciliation_halt,
    ledger_equity,
    matches_booked_funding_risk_mark,
    pending_funding_equity_mark,
    risk_limits,
    seed_or_reconcile_equity,
)
from chimera.demo.rules import HedgeTarget, RuleDecision, RuleError, RuleRegistry
from chimera.futures.domain import PositionSide
from chimera.futures.executor import (
    FlattenCause,
    ReconciliationOutcome,
    ReconciliationRequired,
)
from chimera.futures.store import LoadOutcome as StoreLoadOutcome
from chimera.persistence import PersistenceFailure, errno_name
from chimera.recorder.health import RecorderHealthError, read_heartbeat
from chimera.recorder.sink import RecorderSinkError, write_json_atomic
from chimera.risk import RiskEngine, RiskState

logger = logging.getLogger(__name__)

__all__ = [
    "DemoRunner",
    "RunnerState",
    "RunnerError",
    "TickOutcome",
    "RUNNER_STATE_SCHEMA",
    "RUNNER_STATE_SCHEMAS_READ",
    "RecoveryCause",
    "DemoInspection",
]

RUNNER_STATE_SCHEMA = "chimera.demo-runner-state/2"

#: The runner-state schemas this build will read, newest first.
#:
#: Version 2 adds ``last_reconcile_minute_ms``, the anchor of section 8.1's
#: hourly reconciliation. A version 1 file does not carry it, and its absence is
#: read as "no reconciliation has been performed", which makes the next complete
#: minute reconcile. That is the conservative direction and it is stated rather
#: than assumed: the other reading -- "reconciled just now" -- would let a
#: restart onto an old file postpone the check, which is precisely the
#: restart-avoidance the cadence is persisted to prevent.
#:
#: Nothing a version 1 file already carried changes meaning. The bump exists so
#: that the absence of the new field is a fact this build KNOWS about, rather
#: than a default it silently supplies under a schema id that promised the field
#: was never there.
RUNNER_STATE_SCHEMAS_READ: tuple[str, ...] = (
    RUNNER_STATE_SCHEMA,
    "chimera.demo-runner-state/1",
)

MINUTE_NS = 60_000_000_000
_MS_TO_NS = 1_000_000
ZERO = Decimal("0")
SPOT_LEG = "spot"
PERP_LEG = "perp"


class RunnerError(RuntimeError):
    """The runner cannot proceed, and proceeding anyway would produce false evidence."""


class RunnerState(str, Enum):
    """Section 8.1's states.

    RECOVERY appears in section 8.1's transition block but has no row in the
    state table, and RECOVER -- one character apart -- has a row. Recorded in the
    PR rather than resolved by invention: RECOVERY is implemented as the
    *transition* out of HALT, which lands in RECOVER, so it has no dwell and
    therefore needs no row. `RecordKind.RECOVERY` (PR-09's enum) remains the name
    of the log record written on that path.
    """

    STARTUP = "STARTUP"
    SELF_CHECK = "SELF_CHECK"
    RECOVER = "RECOVER"
    READY = "READY"
    DATA_READY = "DATA_READY"
    RULE_EVALUATION = "RULE_EVALUATION"
    RISK_CHECK = "RISK_CHECK"
    EXECUTION = "EXECUTION"
    RECONCILIATION = "RECONCILIATION"
    PERSISTENCE = "PERSISTENCE"
    REPORTING = "REPORTING"
    #: Canonical R1-f: the READY gate found the feed stale. Not a HALT -- Aegis
    #: is untouched, the position is held, and the gate leaves it by itself when
    #: a fresh minute is published. See `DemoRunner.check_feed`.
    FEED_STALLED = "FEED_STALLED"
    HALT = "HALT"
    SHUTDOWN = "SHUTDOWN"


#: Every state name, for the metric sweep. Whoever composes the runner's
#: `RunnerTelemetry` passes it (`tools/demo_run._load`, `tests/demo_harness`).
_STATE_NAMES: tuple[str, ...] = tuple(state.value for state in RunnerState)


class RecoveryCause(str, Enum):
    """Why section 9.3's RECOVERY record was written. A bounded vocabulary.

    The two crash causes are named for WHICH FILE IS BEHIND, and the direction is
    the whole content of the name:

    ``LOG_BEHIND_STATE``
        Section 9.3's own: the state files were written and the record was not,
        so the stores describe a position no record does.

    ``LOG_AHEAD_OF_STATE``
        The record was committed and the runner-state file naming it was not.
        Before PR-10R this condition was reported under the name
        ``LOG_BEHIND_STATE``, which says the opposite of what had happened. The
        old name is not reused for it and not redefined: the inverted label is
        replaced by the accurate one, and section 9.3's name keeps section 9.3's
        meaning.

    ``TORN_TAIL``
        A crash between the write and the ``fsync``. Not a claim about any
        record: the bytes never formed one.

    ``LOG_FORGED``
        A complete record that does not verify. Never recovered from, never
        repaired, and here only so that a refusal has a name.

    The last three are canonical **R1-c**'s, and they are added rather than
    borrowed. Every name above is about WHICH OF TWO FILES IS BEHIND after a
    crash, and none of that applies to a ``risk.json`` that is absent, corrupt or
    foreign: no crash produces one, and reporting it as ``LOG_BEHIND_STATE`` or
    ``LOG_AHEAD_OF_STATE`` would state a direction that is not the case -- the
    mistake PR-10R had to undo once already. Their meanings are
    :class:`chimera.demo.risk_continuity.RiskContinuityFault`'s, and the values
    are taken from it so that one vocabulary cannot drift from the other:

    ``RISK_STATE_ABSENT``
        There is no ``risk.json`` and the verified decision log holds records.

    ``RISK_STATE_UNREADABLE``
        There is one, it could not be believed, and the log holds records.

    ``RISK_STATE_PRE_SCHEMA``
        There is one, it is the pre-schema halt record, and the log holds
        records.

    ``RISK_STATE_MISMATCH``
        There is a readable, current-schema one and it is not the state the log
        last recorded.
    """

    TORN_TAIL = "TORN_TAIL"
    LOG_BEHIND_STATE = "LOG_BEHIND_STATE"
    LOG_AHEAD_OF_STATE = "LOG_AHEAD_OF_STATE"
    LOG_FORGED = "LOG_FORGED"
    RISK_STATE_ABSENT = RiskContinuityFault.RISK_STATE_ABSENT.value
    RISK_STATE_UNREADABLE = RiskContinuityFault.RISK_STATE_UNREADABLE.value
    RISK_STATE_PRE_SCHEMA = RiskContinuityFault.RISK_STATE_PRE_SCHEMA.value
    RISK_STATE_MISMATCH = RiskContinuityFault.RISK_STATE_MISMATCH.value
    #: R1-i: the pre-allocated emergency record holds a persistence failure (or
    #: could not be read). Names what the record says; asserts nothing about
    #: which writes reached disk before the process stopped.
    PERSISTENCE_FAILURE = "PERSISTENCE_FAILURE"
    #: R1-i: an operator command's ``requested`` record has no completion
    #: record. Asserts nothing about which of its writes reached disk: what the
    #: files hold now is judged by the same restart checks as any other state.
    OPERATOR_INCOMPLETE = "OPERATOR_INCOMPLETE"
    #: R1-i: Aegis's per-symbol exposure differed from what the stores hold and
    #: was set to the stores'. See `DemoRunner._resync_exposure`.
    EXPOSURE_RESYNC = "EXPOSURE_RESYNC"


#: R1-i's causes, which like R1-c's are not a claim about any MINUTE: a record
#: about a persistence failure or an unfinished operator command excludes no
#: minute from the campaign's evidence.
R1I_RECOVERY_CAUSES: frozenset[RecoveryCause] = frozenset(
    {
        RecoveryCause.PERSISTENCE_FAILURE,
        RecoveryCause.OPERATOR_INCOMPLETE,
        RecoveryCause.EXPOSURE_RESYNC,
    }
)

#: R1-i: every dispute kind the CARRY LEDGER can hold, and what `resolve --ledger
#: KIND` does about it. ``REBOOK`` re-derives what the stores and executors hold
#: deterministically and clears the dispute; the value of a ``REFUSE`` entry is
#: the fact nothing in the state directory can supply, which the refusal names,
#: and the dispute is left exactly as it is. The leg reconciliation dispute is
#: not here: its one clearing path is `resolve --symbol`.
REBOOK = "REBOOK"
LEDGER_DISPUTES: Mapping[str, str] = {
    "ledger_store_mismatch": REBOOK,
    "funding_booking_torn": REBOOK,
    "stale_leg": REBOOK,
    "asymmetric_close": REBOOK,
    "ledger_unreadable": (
        "the carry ledger's own history -- per-leg slippage, the owed funding "
        "entries, the observation instants and every cash movement before the "
        "file became unreadable -- exists in no other file"
    ),
    "ledger_capital_mismatch": (
        "which capital this campaign was opened with: the ledger and the "
        "configuration disagree, and a resolve cannot choose the campaign's identity"
    ),
    "spot_ledger_regressed": (
        "which of two fee histories is the spot leg's: its executor holds less than "
        "the ledger already booked, so its accumulators were reset"
    ),
    "perp_ledger_regressed": (
        "which of two fee histories is the perpetual leg's: its executor holds less "
        "than the ledger already booked, so its accumulators were reset"
    ),
    "spot_store_unreadable": (
        "what the spot leg holds: its store could not be read and the dry-run venue "
        "reports only from that store"
    ),
    "perp_store_unreadable": (
        "what the perpetual leg holds: its store could not be read and the dry-run "
        "venue reports only from that store"
    ),
    "identity_violation": (
        "which of the ledger's own entry fields is wrong: the basis identity is "
        "computed from the ledger alone, so no other file can say"
    ),
    "ledger_behind_log": (
        "what the ledger held after the log's last ledger record: the file holds "
        "less than the log committed and no other file holds the difference"
    ),
}


def ledger_dispute_kind(reason: str) -> str:
    """The kind a carry-ledger dispute reason names: its text before the first colon."""
    return reason.split(":", 1)[0].strip()


#: The causes that are not a claim about any MINUTE. R1-c's findings are about a
#: FILE: no minute was left part-recorded, nothing was lost from the campaign's
#: evidence, and writing an ``evidence_excluded_minute`` for one would exclude a
#: minute the parity tool goes on reading -- two files disagreeing about what
#: this campaign excluded, which is exactly what `_write_recovery`'s null for
#: ``LOG_AHEAD_OF_STATE`` exists to avoid.
#:
#: `tools/replay_parity.py::EXCLUDING_RECOVERY_CAUSES` leaves them out for the
#: same reason, and `tests/test_r1c_risk_json_continuity.py` holds the two sets
#: apart so neither can grow into the other unnoticed.
CAUSES_WITHOUT_AN_AFFECTED_MINUTE: frozenset[RecoveryCause] = frozenset(
    RecoveryCause(fault.value) for fault in RiskContinuityFault
)


@dataclass(frozen=True)
class _Recovery:
    """What :meth:`DemoRunner._triage_log` found, carried to the RECOVERY record.

    Triage runs before the log can be appended to, so what it learns has to
    survive until there is somewhere to write it down.
    """

    cause: RecoveryCause
    reason: str
    recoverable: bool
    truncated_bytes: int = 0
    records_verified: int = 0
    #: The chain head the log actually ends on, adopted when the state file lagged.
    adopted_head: str = ""
    #: The minute the log's newest committed record carries, read during triage
    #: for the same reason the chain head is: `_append(STARTUP)` writes a record
    #: of its own, so by the time the RECOVERY record is written the "newest
    #: record" is the runner's own STARTUP and no longer the crash's.
    committed_minute_ms: int | None = None
    #: That record's KIND. A minute is finished by exactly one record, and it is
    #: not always the last one appended for it: FUNDING, RECONCILIATION and
    #: LIQUIDATION_TOUCH are all written for minute M BEFORE `mark_processed(M)`.
    #: So a tail of one of those means the minute was STARTED and never decided,
    #: which is a different crash from one that ends on the minute's DECISION.
    committed_minute_kind: str = ""
    #: Whether that minute's finishing record precedes the tail (R1-f's stall
    #: tick appends after it). See `DemoRunner._last_record_minute`.
    committed_minute_decided: bool = False
    completed_suffix_minute_ms: int | None = None
    reconciled_suffix_minute_ms: int | None = None
    #: Canonical R1-c's finding, when this recovery is one. `record_block()` on
    #: `chimera.demo.risk_continuity.RiskContinuity` builds it, and it rides
    #: INSIDE the `recovery` block rather than in a `risk` one: section 9.1's
    #: `risk.state_hash` is what the next start compares against, so putting the
    #: disputed hash there would make the dispute its own evidence.
    risk_continuity: Mapping[str, Any] | None = None
    #: R1-i's findings ride inside the `recovery` block too: the emergency
    #: record's contents, or the unfinished operator request.
    extra: Mapping[str, Any] | None = None


@dataclass
class TickOutcome:
    """What one minute did. Returned so a caller can assert on it."""

    minute_ms: int
    state: RunnerState
    #: The record the minute wrote, or None when it was DEFERRED (R1-g): not
    #: decidable yet, nothing written, the cursor where it was. A deferral is
    #: not an outcome for the minute -- the minute has not been reached -- so it
    #: has no record kind. See `DemoRunner._deferred`.
    kind: RecordKind | None
    decisions: list[RuleDecision] = field(default_factory=list)
    vetoed: bool = False
    executed: bool = False
    detail: str = ""
    record_hash: str = ""


class DemoRunner:
    """Section 12.3's interface: `DemoRunner(config, root, clock)`.

    ``root`` is the recorder's storage root, read-only. The runner's own files
    live under the configured ``state_dir``, which is never inside it.
    """

    def __init__(
        self,
        config: DemoConfig,
        root: str | Path,
        clock: RunnerClock | None = None,
        *,
        contract: Any,
        inspection_factory: Callable[[], DemoInspection],
        risk_factory: Callable[[Callable[[], float]], RiskEngine],
        position_factory: Callable[[RiskEngine, Callable[[], float]], HedgedPosition],
        rules: RuleRegistry,
        capital: Decimal,
        software: Mapping[str, Any] | None = None,
        telemetry: Any,
    ) -> None:
        self.config = config
        self.root = Path(root)
        self.clock = clock or RunnerClock()
        self.contract = contract
        self.state_dir = Path(config.runner_setting("state_dir"))
        # First, before any active object can check a switch, seed equity,
        # bootstrap a store, repair a log tail, or persist anything.  This is
        # the evidence the load-time ledger verdict is about.
        self._inspection = inspection_factory()
        self._risk_factory = risk_factory
        self._position_factory = position_factory
        self._risk: RiskEngine | None = None
        self._position: HedgedPosition | None = None
        self.rules = rules
        self.capital = Decimal(capital)
        self.software = dict(software or {})

        # Set before the first `_enter`, because `_enter` publishes through it.
        # Injected so a test can drive the same campaign through a no-op
        # emitter and compare the two decision logs byte for byte; the runner
        # never reads anything back off it, so what is injected cannot decide.
        # REQUIRED rather than built here (R1-e): the real emitter needs the
        # operational wall clock, and a default here would be the runner
        # choosing one -- a second wall clock, beside the one the service loop
        # is given. `tools/demo_run.main` composes both from the same source.
        self.telemetry = telemetry
        self.halt_reason: str | None = None

        persisted = self._load_state()
        self.cursor = FeedCursor(self.root, contract, persisted)

        # `save_state` writes `clock_now_ns` and nothing reads it back. That is
        # deliberate: an earlier build restored it, which allowed an operator
        # command before the new process had observed recorded data and made
        # `start()` fail on LOG_AHEAD_OF_STATE. In that crash window the runner
        # state carries the previous minute while the log already carries the
        # current one, so restoring the state's clock makes the next STARTUP
        # move backwards. Startup must observe the feed; making pre-start
        # operator commands usable would require a separately proved log-tail
        # seeding design and is outside V3-1b.

        raw_reconcile = persisted.get("last_reconcile_minute_ms")
        self.last_reconcile_minute_ms: int | None = (
            None if raw_reconcile is None else int(raw_reconcile)
        )
        self.last_record_hash: str = persisted.get("last_record_hash", "")
        #: Why the ledger AS LOADED holds less than the log already committed.
        #: This is decided once during construction from the read-only snapshot,
        #: before start can repair a torn tail, seed Aegis equity, bootstrap a
        #: store, reconstruct, or book anything. `HedgedPosition` can reconcile
        #: executor fees into a stale ledger, and an emergency flatten can book
        #: enough later costs to hide that the file was behind. A verdict taken
        #: afterwards would therefore be about evidence the command itself had
        #: changed. Startup may add a refusal if the file degrades between
        #: inspection and activation; it may never clear this load-time one.
        self._ledger_regression = self._ledger_regressed_against_the_log()
        #: Canonical R1-c (AEG-4): whether the persisted Aegis state continues
        #: this campaign's decision log. Decided HERE, from the same read-only
        #: snapshot and for the same reason the ledger verdict above is: by the
        #: time `start()` builds the active engine, a first start has already
        #: seeded its capital and an unreadable file has already failed closed,
        #: so a verdict taken afterwards would be about a state this process had
        #: changed. `build_risk_engine` reaches the same verdict from the
        #: engine's own load-time snapshot, which is how the seeding is stopped
        #: before it happens; this copy is what writes the RECOVERY record.
        #: The limits and the ledger's equity are what the equity crash-window
        #: proof needs (`chimera.demo.risk_continuity._crash_transition`); the
        #: equity is read through R1-b's own `ledger_equity`, so the proof and
        #: R1-b's reconciliation compare the same two numbers the same way.
        self._risk_continuity = assess_risk_continuity(
            load=self._inspection.risk_outcome,
            snapshot=self._inspection.risk_state.snapshot(),
            state_dir=self.state_dir,
            limits=risk_limits(config.limits),
            ledger_equity=ledger_equity(self.state_dir, capital=self.capital),
            capital=self.capital,
            exposures=self._inspection.exposures,
        )
        self._inspection_ledger_unreadable = (
            self._inspection.ledger.outcome is LoadOutcome.UNREADABLE
        )
        self._inspection_ledger_complaint = self._inspection.ledger.disputed
        #: R1-i: the pre-allocated emergency record, as found. Read here, before
        #: anything this process does can write it -- `start()` arms a missing
        #: one, and a failure trips one -- so the verdict is about what the LAST
        #: process left behind. Read-only: `status` reports it without `start()`.
        self._emergency = emergency.read_trace(self.state_dir)
        #: R1-i: what this run's `start()` established, which the operator
        #: commands consult rather than re-deriving: the SELF_CHECK refusal, if
        #: there was one, and whether RECOVER's `reconstruct()` ran and agreed.
        self._self_check_problem: str | None = None
        self._reconstructed = False
        self._log: DecisionLog | None = None
        self._config_hash = _config_hash(config)
        self._enter(RunnerState.STARTUP)

    @property
    def risk(self) -> RiskEngine:
        if self._risk is None:
            raise RunnerError("risk engine is not available before the clock starts")
        return self._risk

    @property
    def position(self) -> HedgedPosition:
        if self._position is None:
            raise RunnerError("hedged position is not available before the clock starts")
        return self._position

    @property
    def inspection(self) -> DemoInspection:
        """A read-only status view, whether or not the runtime has started."""
        if self._risk is not None and self._position is not None:
            return DemoInspection.from_active(self._risk, self._position)
        return self._inspection

    def _ledger_for_read(self) -> CarryLedger:
        """The active ledger when one exists, otherwise the load-time view."""
        if self._position is not None:
            return self._position.ledger
        return self._inspection.ledger

    def _require_active(self, operation: str) -> None:
        """Refuse mutations until startup has supplied authoritative time."""
        if self._risk is None or self._position is None:
            raise RunnerError(
                f"{operation} is unavailable before start() establishes recorded time"
            )

    def _enter(self, state: RunnerState) -> RunnerState:
        """The one place `self.state` changes, so the gauge cannot drift from it.

        Section 8.1's STARTUP row opens a metrics endpoint and REPORTING emits
        metrics; a state gauge updated at each call site would eventually miss
        one, and a dashboard showing the wrong state during an incident is worse
        than one showing none.

        What is published is the state's NAME, by value, to something that
        returns nothing. `self.state` is already set when the call is made, so
        even an emitter that raised could not leave the runner in a state it does
        not believe it is in.
        """
        self.state = state
        self.telemetry.on_state(state.value)
        return state

    # ------------------------------------------------------------------
    # persisted runner state
    # ------------------------------------------------------------------
    @property
    def state_path(self) -> Path:
        return self.state_dir / "runner_state.json"

    def _load_state(self) -> dict[str, Any]:
        path = self.state_dir / "runner_state.json"
        if not path.is_file():
            return {}
        import json

        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise RunnerError(
                f"the runner state at {path} could not be read: {exc}. It is refused rather "
                "than replaced, because starting from an empty cursor would reprocess "
                "minutes that already have decision records"
            ) from exc
        if payload.get("schema") not in RUNNER_STATE_SCHEMAS_READ:
            raise RunnerError(
                f"{path} declares schema {payload.get('schema')!r}, not one of "
                f"{list(RUNNER_STATE_SCHEMAS_READ)}"
            )
        return payload

    def save_state(self) -> None:
        """Atomic, via the recorder's own writer rather than a second one."""
        payload = {
            "schema": RUNNER_STATE_SCHEMA,
            "campaign_id": self.config.campaign_id,
            "last_minute_processed": self.cursor.last_minute_processed,
            "last_record_hash": self.last_record_hash,
            "clock_now_ns": self.clock.now_ns if self.clock.started else None,
            # Section 8.1's "every 60 minutes", anchored to a PROCESSED MINUTE
            # and persisted. Both halves are load-bearing. Anchoring to the
            # minute rather than to a counter of ticks since this process started
            # is what makes the schedule a function of the campaign's minutes, so
            # a replay of those minutes reconciles at the same ones; persisting
            # it is what stops a restart every fifty-nine minutes from postponing
            # the check for ever.
            "last_reconcile_minute_ms": self.last_reconcile_minute_ms,
        }
        try:
            write_json_atomic(self.state_path, payload)
        except (RecorderSinkError, OSError) as exc:
            # R1-i: a runner state that cannot be written is a process failure.
            # The recorder's writer reports an OSError as `RecorderSinkError`;
            # only that shape is a persistence failure, and anything else it
            # raises is a defect and propagates as itself.
            cause = exc if isinstance(exc, OSError) else exc.__cause__
            if not isinstance(cause, OSError):
                raise
            raise PersistenceFailure(self.state_path.name, "write", errno_name(cause)) from exc

    # ------------------------------------------------------------------
    # the log
    # ------------------------------------------------------------------
    @property
    def log(self) -> DecisionLog:
        if self._log is None:
            self._log = DecisionLog.open(self.state_dir)
        return self._log

    def _append(self, kind: RecordKind, minute_ns: int, payload: Mapping[str, Any]) -> str:
        """Write one record, then move `last_record_hash`.

        Section 9.3's ordering: the chain head only moves once the record it
        names is on disk, so a crash between the two re-reads a log whose tail
        is one ahead of the persisted head, which SELF_CHECK detects.
        """
        record = {
            "kind": kind.value,
            "minute": iso_minute(minute_ns),
            "runner_now_ns": self.clock.now_ns,
            "config_hash": self._config_hash,
            "software": self.software,
            **dict(payload),
        }
        try:
            appended = self.log.append(record)
        except Exception as exc:
            # Counted, then re-raised. A failed append is a failure of the
            # evidence; without the counter it is visible only in a log file
            # nobody is watching at 03:00.
            self.telemetry.on_log_write_error()
            # R1-i: a commit the filesystem refused -- or any append to a log
            # that already refused one -- is a PERSISTENCE failure, and ends the
            # process rather than reaching an `except Exception` that would turn
            # it into an ordinary HALT whose own writes fail the same way. A
            # refusal that is not the disk's (a clock moving backwards, a
            # malformed payload, a forged tail) is re-raised unchanged.
            cause = exc if isinstance(exc, OSError) else exc.__cause__
            if isinstance(cause, OSError) or (self._log is not None and self._log.failed):
                raise PersistenceFailure(
                    LOG_DIR_NAME,
                    "append",
                    errno_name(cause) if isinstance(cause, OSError) else "UNKNOWN",
                ) from exc
            raise
        self.last_record_hash = appended.record_hash
        self.telemetry.on_record(kind.value)
        return appended.record_hash

    # ------------------------------------------------------------------
    # STARTUP -> SELF_CHECK -> RECOVER -> READY
    # ------------------------------------------------------------------
    def start(self, *, now_ns: int | None = None, allow_dirty: bool = False) -> RunnerState:
        """Run the three states before the tick loop. Returns where it stopped."""
        self._enter(RunnerState.STARTUP)
        verification = verify_log(self.state_dir / LOG_DIR_NAME)
        journal_problem = self._journal_anchor_problem(verification)
        if journal_problem is not None:
            # A normal HALT appends and saves a new head. Here the original
            # journal and state must survive unchanged for the next inspection.
            self.halt_reason = journal_problem
            logger.critical("Runner HALTED: %s", journal_problem)
            return self._enter(RunnerState.HALT)
        # R1-i: the emergency reserve exists before anything that can fail.
        # Before the first write, because a torn-tail repair, a seeded
        # equity, the STARTUP record -- is one that can meet a full disk.
        self._arm_emergency()
        # R1-i: the decision clock never starts behind the committed log tail.
        # The cursor's next minute is where a campaign's clock has always been
        # seeded, and in every ordinary state it is at or past the tail. It is
        # not when `runner_state.json` lags the log (the LOG_AHEAD window) by
        # more than a minute, or is gone -- and an operator command from a
        # fresh process would then append a record the log refuses as moving
        # the clock backwards. The tail is read from a VERIFIED log only: a
        # forged one is not a source of time (`start()` refuses it below, and
        # nothing is appended to it).
        tail_ns = None if verification.is_forged else verification.last_runner_now_ns
        if now_ns is not None:
            self.clock.observe(int(now_ns))
        elif not self.clock.started:
            seed = self._fresh_start_instant_ns()
            if seed is None and tail_ns is None:
                raise RunnerError(
                    "there is no minute to start from: the recorder has written no "
                    "normalized day under this root. The runner does not invent a start "
                    "instant; a campaign begins where the evidence begins"
                )
            if seed is not None:
                self.clock.observe(seed)
        if tail_ns is not None:
            self.clock.observe(int(tail_ns))

        if self._risk is None:
            # One bound callable object, not three separately created bound
            # methods: Aegis and both executors share one time domain and one
            # injection path for this active runtime.
            decision_time = self.clock.time
            self._risk = self._risk_factory(decision_time)
            self._position = self._position_factory(self._risk, decision_time)
            active_regression = self._ledger_regressed_against_the_log()
            if self._ledger_regression is None:
                self._ledger_regression = active_regression

        # Triage the log BEFORE the first append, and the order is the whole
        # point. Appending opens the log, and `DecisionLog.open` refuses a tail
        # that does not verify -- so a crash that left a torn tail made every
        # branch of the recovery path below unreachable through the only entry
        # point there is: `start()` raised `DecisionLogTailError` and the
        # campaign died on a traceback. Triage also has to read the PERSISTED
        # chain head before the STARTUP record replaces it, or section 9.3's
        # "its record_hash equals last_record_hash" compares the runner's own
        # STARTUP record against itself and can never disagree.
        triage = self._triage_log(verification)
        if triage is not None and not triage.recoverable:
            return self._halt(triage.reason)

        # Canonical R1-c, and before the first append for a reason of its own:
        # from here on startup WRITES -- `reconstruct()` adopts venue positions
        # through `RiskEngine.update_position`, and a kill-switch look mirrors a
        # file -- and every one of those writes would land on the very
        # `risk.json` this finding is about. Sealing first is what makes
        # "preserved exactly as it is" true rather than nearly true.
        #
        # `build_risk_engine` has already sealed the three faults no crash can
        # produce; this covers the fourth, which had to wait for the triage
        # above to say whether a crash explains it.
        continuity_stands = self._risk_continuity_stands(triage)
        if continuity_stands:
            self.risk.halt_for_continuity_dispute(self._risk_continuity.halt_reason)
        elif self.risk.continuity_pending:
            # The other verdict on a `RISK_STATE_MISMATCH` `build_risk_engine`
            # held: a crash explains it, so the file is this campaign's own state
            # one window ahead of the log. Only NOW may anything write to it, and
            # the first writer is the one the hold deferred -- R1-b's
            # reconciliation against the carry ledger, which every loaded
            # restart owes and which ran BEFORE this verdict until it was found
            # to persist its `equity_dispute:` halt over bytes this very check
            # might have had to preserve. The kill switch is looked at below, as
            # it always was for this case.
            self.risk.release_continuity_hold()
            if not matches_booked_funding_risk_mark(self.risk, self.position.ledger):
                seed_or_reconcile_equity(
                    self.risk, capital=self.capital, state_dir=self.state_dir
                )

        self._append(
            RecordKind.STARTUP,
            self._minute_ns(),
            {
                "campaign_id": self.config.campaign_id,
                "profile": self.config.profile.value,
                # `protocol_frozen` always; `protocol_hash` only once there IS
                # one. The log holds every field whose name ends in `_hash` to
                # sha256:<64 hex>, and a campaign whose S2 protocol is not yet
                # frozen has a null one -- so the fact is recorded as a boolean
                # rather than by writing a null into a hash field, and the
                # record still says plainly that no protocol governed the run.
                "protocol_frozen": self.config.protocol_frozen,
                **(
                    {"protocol_hash": self.config.protocol_hash}
                    if self.config.protocol_hash
                    else {}
                ),
                "allow_dirty": bool(allow_dirty),
                "rules": list(self.rules.ids),
                # Canonical R1-c: whether THIS run's Aegis is sealed by a
                # continuity dispute. Settled above (and by `build_risk_engine`)
                # and never changed for the rest of the run, so it is per-run
                # provenance: a sealed engine persists nothing, and the next
                # start must not read this run's HALT/RESUME/OPERATOR records as
                # statements about `risk.json`. See
                # `chimera.demo.risk_continuity.read_log_risk_history`.
                RISK_CONTINUITY_SEALED_FIELD: self.risk.continuity_disputed,
            },
        )

        self._enter(RunnerState.SELF_CHECK)
        problem = self.self_check(allow_dirty=allow_dirty)
        if problem is not None:
            self._self_check_problem = problem
            # P1 #2: the one SELF_CHECK finding the recovery may still run
            # under is the persisted asymmetric close -- the same one the
            # halted start's booking was admitted under, and the one the
            # principal crash scenario leaves standing beside a booked
            # settlement whose record never landed. A process death inside
            # that booking persists this dispute with its own saves, so
            # returning here as every other finding does would leave the
            # settlement's evidence unwritten for as long as the dispute
            # stands -- and `resume` refuses a dispute, so nothing else would
            # ever write it. The re-evidence step is fail-closed itself: it
            # writes nothing it cannot verify, and its refusal halts with the
            # reason. Every OTHER finding returns exactly as before.
            if str(problem).startswith("dispute: asymmetric_close"):
                recovery_problem = self._re_evidence_funding()
                if recovery_problem is not None:
                    return self._halt(recovery_problem)
            return self._halt(problem)

        self._enter(RunnerState.RECOVER)
        if triage is not None:
            self._write_recovery(triage)
        # Canonical R1-c's record, beside section 9.3's rather than instead of
        # it. A crash and a risk state that does not continue the log are two
        # independent findings -- a torn tail says nothing about `risk.json`,
        # and a missing `risk.json` says nothing about the tail -- so each gets
        # its own RECOVERY record rather than one of them displacing the other
        # out of the single `cause` a `_Recovery` can carry. The campaign then
        # stops on the halt raised above, below.
        #
        # Also written when a crash-window proof is what deferred the finding:
        # unlike the triage-covered deferral above, `_triage_log` wrote nothing
        # for those shapes (they touch Aegis alone), so this is the only record
        # the window gets. It is not double-reporting one crash under two names,
        # because there is no other name for it. Such a run is NOT sealed, and
        # its STARTUP record above says so.
        if continuity_stands or self._risk_continuity.crash_transition:
            self._write_risk_continuity_recovery()
        # R1-i: an operator command whose `requested` record has no completion.
        # Its own finding, beside the crash triage's: LOG_AHEAD_OF_STATE says
        # which file lagged, this says an operator action was left unfinished.
        self._write_incomplete_operator_recovery()
        # R1-i: a persistence failure the last process recorded in the
        # emergency reserve. Recorded in the log (once per trace) and halted on
        # BEFORE `reconstruct()` may judge the state files a failed write left
        # behind: a campaign that stopped on a broken disk is not declared
        # healthy by the next start. `resolve --emergency` acknowledges it.
        if self._emergency.needs_attention:
            self._write_emergency_recovery()
            return self._halt(f"persistence_failure: {self._emergency.summary()}")
        # P1 #2: the funding evidence a process death may have left standing
        # -- a settlement booked on the carry ledger whose FUNDING record the
        # log does not hold. BEFORE the resync and the interrupted-touch
        # recovery below, because both of those may book MORE funding, and the
        # ledger's serialization guard refuses a second settlement under a
        # standing slot: the standing one is recovered first. The step is
        # idempotent and refuses everything it cannot verify.
        recovery_problem = self._re_evidence_funding()
        if recovery_problem is not None:
            return self._halt(recovery_problem)
        # R1-i: Aegis counts what the stores hold, whatever a crash left.
        self._resync_exposure()
        # R1-i: a liquidation flatten the last process began and did not finish.
        touched = self._interrupted_touch()
        if touched is not None:
            return self._complete_interrupted_touch(touched)
        outcome = self.position.reconstruct()
        if outcome.state is HedgeState.DISPUTED:
            return self._halt(f"dispute: {outcome.detail}")
        self._reconstructed = True
        # Checked for its effect, not its return: `RiskEngine.halt` keeps the
        # FIRST reason, so an engine already halted here -- by
        # `build_risk_engine`'s own `check_kill_switch` call, or by R1-c's
        # continuity seal above -- is untouched by a fresh switch, and
        # `self.risk.state` already carries whichever reason came first.
        # Reporting `"kill_switch"` unconditionally here, as this used to,
        # relabelled a continuity dispute -- which never re-engages the switch,
        # since `_persist` refuses the write -- as an ordinary kill-switch halt
        # on the very same restart.
        self.risk.check_kill_switch()
        if self.risk.state.halted:
            problem = self._book_owed_funding()
            return self._halt(problem or self.risk.state.halt_reason or "risk halted")

        # R1-f: a stall the log left open is still open. A restart is not news
        # about the feed, so it is not READY until the gate sees a fresh minute.
        self._enter(RunnerState.FEED_STALLED if self._feed_stall_open() else RunnerState.READY)
        self.save_state()
        return self.state

    def _fresh_start_instant_ns(self) -> int | None:
        """The instant a fresh process's `start()` seeds its decision clock at.

        The close of the next minute to process. Recorded, never the wall clock,
        and a function of the persisted cursor alone. R1-j names it because an
        operator command always runs in such a process (the state directory's
        lock keeps the service out), so its records carry this instant, and a
        replay of that command has to observe the same one
        (:meth:`apply_operator_action`).
        """
        first = self.cursor.next_minute_ms()
        return None if first is None else first * _MS_TO_NS + MINUTE_NS

    def apply_operator_action(
        self, command: str, note: str, *, replay_action: Mapping[str, str]
    ) -> TickOutcome:
        """R1-j: replay one committed operator action, as the CLI ran it.

        The CLI runs `flatten` and `resume` in a fresh process, whose `start()`
        seeds the decision clock at :meth:`_fresh_start_instant_ns`; the records
        the command writes carry that instant. A replay performs the command in
        its own running process, so it first observes the same instant, then
        calls the same method the CLI calls. The clock is a maximum, so this
        moves nothing a later minute decides: the next tick observes that very
        close anyway.

        ``replay_action`` (the action's id and the file's hash) goes into the
        command's ``operator`` blocks, so each replayed record says which
        committed action produced it. Anything the method refuses -- a runner
        that is not halted for `resume`, an unprocessed campaign for `flatten` --
        propagates as the `RunnerError` it is: a committed action the replay
        cannot perform is a refusal, never a skip.
        """
        if command not in ("flatten", "resume"):
            raise RunnerError(
                f"`{command}` has no deterministic replay counterpart; only flatten and "
                "resume are replayed"
            )
        seed = self._fresh_start_instant_ns()
        if seed is not None:
            self.clock.observe(seed)
        if command == "flatten":
            return self.flatten(note, replay_action=replay_action)
        return self.resume(note, replay_action=replay_action)

    def _book_owed_funding(self) -> str | None:
        """R1-g: book, on a halted start, a settlement owed across a flatten.
        Returns a halt reason.

        A funding minute that waits for its row still lets the safety pass
        flatten the position and halt (`_deferral_safety`). The settlement is
        owed all the same -- the leg was held across the instant -- but the only
        path that books it is a tick, and a halted runner ticks nothing, so the
        live ledger lost it while a replay of the finished files booked it
        (independent re-review of PR #108, N2). The instant and the leg held
        across it are recorded when the deferral begins
        (`HedgedPosition.note_funding_owed`), so this books it once the row
        exists: `_settle_funding`, the tick's own, on the minute a tick would
        have booked it in -- the row's window, or the first complete minute
        after it -- on the recorded leg and in its recorded window. Only once
        that exposure is over (`HedgedPosition.owed_to_fallback`): a flatten
        took the leg, or a touch ended it, and then only a row stamped before
        the touch's close is booked (RR-1). An entry whose leg and window are
        still held is left alone -- a resumed tick answers its row the ordinary
        way, and an operator flatten makes the next start book it (RR-2,
        RR-3). Nothing is
        decided, no rule runs, nothing is ordered, the position is not touched
        and the runner stays halted. Aegis is told the equity the booking moved,
        as a stall tick's booking does, since no PERSISTENCE follows here either.

        Every start of a halted runner asks, so a row that is still missing is
        asked for again by the next one; a booked settlement is in ``settled``
        and its entry left the ledger in the same save, so no start books it
        twice. Nothing is booked for a sealed Aegis or a ledger that may not
        speak: both are halts whose files are evidence.
        """
        ledger = self.position.ledger
        if (
            not ledger.state.funding_owed
            or self.risk.continuity_disputed
            or not self._ledger_may_speak()
        ):
            return None
        try:
            stamps = sorted(int(row[_SETTLEMENT_FIELD]) for row in self.cursor.settlements())
            newest = self.cursor.latest_minute_ms()
        except FeedNotReady:
            return None  # the next start reads it
        except Exception as exc:
            return f"funding_source_unreadable: {exc}"
        for stamp in stamps:
            # A row stamped after a touch ended the recorded leg resolves the
            # entry here, unbooked, and is not handed to `_settle_funding`: the
            # stores may still hold that leg (a crash before the flatten), and
            # the tick's own booking would charge it as the ordinary exposure.
            if self.position.drop_funding_owed_after_exposure(stamp * _MS_TO_NS):
                self._save_ledger()
                continue
            if newest is None or self.position.owed_to_fallback(stamp * _MS_TO_NS) is None:
                continue
            for minute in range((stamp - 1) // 60_000 * 60_000, newest + 60_000, 60_000):
                try:
                    state = self.cursor.state_for(minute, now_ns=self.clock.now_ns)
                except FeedNotReady:
                    return None
                except Exception as exc:
                    return f"feed_unreadable: {exc}"
                if state.complete:
                    problem = self._settle_funding(minute, state, stalled=True)
                    if problem is not None:
                        return problem
                    break
        return None

    # ------------------------------------------------------------------
    # P1 #2: the funding record a process death may have left unwritten
    # ------------------------------------------------------------------
    def _re_evidence_funding(self) -> str | None:
        """Complete the FUNDING record a process death left unwritten, or say why.

        A death between the booked ledger's save and the record's append
        leaves a settlement economically booked, counted by Aegis, and
        recorded NOWHERE -- the rate, mark, notional and side existed only in
        the record that never landed, and the booking's own save destroyed the
        guard and the owed entry that said the instant was mid-flight. The
        version 4 evidence slot is what survives that window, and this step is
        what turns it back into the journal's own record.

        The slot is believed only against three independent sources, each
        checked before anything is written:

        * the recorder's own settlement row -- the id, symbol, rate and mark
          the slot names must be the row's, re-read now;
        * the booked minute's own recorded digests -- the parquet the slot was
          booked against must be the parquet that is there now;
        * the ledger's own per-side totals -- the flow recomputed from the
          slot's inputs (amendment A10's table, written once in
          ``chimera.futures.accounting``) must be exactly the movement
          between the log's last FUNDING record's totals and the ledger's.

        And Aegis's accounting is proved, not assumed: the slot carries the
        guard as it stood before the settlement, and the live guard must be
        that prior carried through the real note -- ``counted`` -- or unmoved
        by it (a zero-rate settlement). A guard that reads as if the
        settlement was never noted is a contradiction the production order
        cannot produce -- the note persists BEFORE the ledger's booking save
        -- and is refused with both states named rather than re-noted: a
        double note is a fabricated guard, whatever the file looks like.

        Nothing is invented on any refusal: the halt names what was checked
        and what was found, the bytes on disk are left exactly as they were,
        and the slot stands for the next start to try again with better files.

        **States, and what each may do.** The slot's instant is:

        * in the log's FUNDING records -- the record is committed. A pending
          equity mark is completed from that record before the slot retires;
        * not on this ledger and not on the executor -- a pre-booking death
          left a dangling intent; it is forgotten, and the owed entry still
          on disk is what the next booking works from;
        * on the executor and not this ledger -- the torn window, and
          ``resolve --ledger funding_booking_torn`` owns it; the slot is LEFT
          as the evidence that resolve's completion is re-evidenced from;
        * booked here with no record -- the re-evidence itself.

        A ledger with NO slot (written before version 4, or a hand-edited
        one) may not re-evidence anything: a settled instant with neither a
        record nor a resolution in the log is named as unrecoverable --
        ``funding_record_unrecoverable`` -- because writing its record would
        mean inventing its inputs. The one exemption is the valid legacy
        resolution: a settled instant whose ``funding_booking_torn``
        completion the log already holds was re-booked by the operator path
        this build documents, and stands as it is.
        """
        ledger = self.position.ledger
        slot = ledger.state.funding_evidence
        if slot is None:
            return self._unrecorded_settlement_complaint()
        instant_ns = int(slot["instant_ns"])
        # A sealed Aegis adjudicates first: its state file is the thing in
        # question, and no record this step would write may restate a hash
        # nothing vouches for. The seal is the fail-closed verdict, kept.
        if self.risk.continuity_disputed:
            return None
        # A persistence-failure trace the operator has not acknowledged stops
        # the start just below this step's main-flow call site; on the
        # pre-halt site the gate is never reached, so the guard is duplicated.
        if self._emergency.needs_attention:
            return None
        if not self._ledger_may_speak():
            return (
                "funding_evidence_unverifiable: the carry ledger's own state is in "
                f"question ({self._ledger_state_complaint()}), so its evidence slot "
                "may not be written into the journal"
            )
        recorded = self._funding_record(instant_ns)
        if recorded is not None:
            mark = slot.get("risk_mark")
            if mark is not None and (
                "after_hash" in mark or pending_funding_equity_mark(self.risk, ledger)
            ):
                problem = self._recover_committed_funding_mark(instant_ns, recorded, mark)
                if problem is not None:
                    return problem
            if ledger.clear_funding_evidence(instant_ns):
                self._save_ledger()
            return None
        if instant_ns not in ledger.state.settled:
            if instant_ns in self.position.booked_settlement_instants():
                return None  # the torn window; the resolve owns it
            # A pre-booking death: the intent never reached the executor, and
            # the owed entry on disk is still the record of what is owed.
            if ledger.clear_funding_evidence(instant_ns):
                self._save_ledger()
            return None
        if instant_ns not in self.position.booked_settlement_instants():
            return (
                "funding_evidence_unverifiable: the carry ledger booked the settlement "
                f"at {instant_ns} but the perpetual executor did not"
            )

        # Booked here, no record: re-evidence. The recorder's own row first.
        row = self._settlement_row(instant_ns)
        if row is None:
            return (
                "funding_evidence_unverifiable: the ledger holds evidence for the "
                f"settlement at {instant_ns} and the recorder holds no row for it, so "
                "the record's own inputs cannot be verified"
            )
        venue_symbol = _venue_symbol(self.contract)
        try:
            settlement = settlement_from_row(
                row,
                position_symbol=self.position.config.perp_symbol,
                venue_symbol=venue_symbol,
            )
        except Exception as exc:
            return f"funding_evidence_unverifiable: the settlement row does not read ({exc})"
        for field_name, got in (
            ("settlement_id", str(settlement.settlement_id)),
            ("symbol", str(settlement.symbol)),
            ("rate", str(settlement.rate)),
            ("mark_price", str(settlement.mark_price)),
        ):
            if str(slot[field_name]) != got:
                return (
                    "funding_evidence_unverifiable: the evidence slot's "
                    f"{field_name} ({slot[field_name]}) is not the recorder row's "
                    f"({got}); the row was not the one the settlement was booked from"
                )
        # The booked minute's own digests, re-read from the recorded files.
        try:
            state = self.cursor.state_for(
                int(slot["booked_minute_ms"]), now_ns=self.clock.now_ns
            )
        except FeedNotReady as exc:
            return f"funding_evidence_unverifiable: the booked minute cannot be read ({exc})"
        except Exception as exc:
            return f"funding_evidence_unverifiable: the booked minute cannot be read ({exc})"
        if not state.complete:
            return (
                "funding_evidence_unverifiable: the minute the settlement was booked "
                "in is no longer complete on the recorded files"
            )
        for field_name, got in (
            ("um_minute_digest", str(state.perp_digest)),
            ("spot_minute_digest", str(state.spot_digest)),
            ("inputs_hash", _prefixed(_inputs_hash(state))),
        ):
            if str(slot[field_name]) != got:
                return (
                    "funding_evidence_unverifiable: the recorded minute's "
                    f"{field_name} is not the one the settlement was booked against; "
                    "the recorded files have changed since the booking"
                )
        # The flow, recomputed from the slot's inputs (amendment A10's sign
        # table: cash_flow = -sign(side) * notional * rate) and cross-checked
        # against the ledger's own per-side movement since the last recorded
        # booking. That baseline includes legacy operator re-books. A standing
        # slot prevents further bookings until this one has a record.
        quantity = Decimal(str(slot["quantity"]))
        sign = 1 if slot["side"] == "LONG" else -1
        try:
            flow = (
                -Decimal(sign)
                * (quantity * Decimal(str(slot["mark_price"])))
                * Decimal(str(slot["rate"]))
            )
        except DecimalException:
            return "funding_evidence_unverifiable: the saved settlement arithmetic failed"
        anchor_paid, anchor_received = self._last_funding_totals(instant_ns)
        paid = ledger.state.funding_paid - anchor_paid
        received = ledger.state.funding_received - anchor_received
        if (paid, received) != (
            -flow if flow < ZERO else ZERO,
            flow if flow > ZERO else ZERO,
        ):
            return (
                "funding_evidence_unverifiable: the flow recomputed from the evidence "
                f"slot ({flow}) is not the movement the ledger holds since its last "
                f"FUNDING record (paid {paid}, received {received}); the booking this "
                "slot names is not the booking the ledger made"
            )
        # Aegis's accounting, proved from the slot's recorded prior.
        prior = (int(slot["funding_adverse_streak"]), bool(slot["funding_halt"]))
        replay = RiskEngine(
            self.risk.limits,
            clock=no_authoritative_time,
            check_kill_switch_at_construction=False,
        )
        replay.state = RiskState.from_dict(
            {
                **self.risk.snapshot(),
                "funding_adverse_streak": prior[0],
                "funding_halt": prior[1],
            }
        )
        replay.note_funding_settlement(
            self.position.config.perp_symbol,
            PositionSide(str(slot["side"])),
            float(Decimal(str(slot["rate"]))),
        )
        after = (replay.state.funding_adverse_streak, replay.state.funding_halt)
        live = (self.risk.state.funding_adverse_streak, self.risk.state.funding_halt)
        if live not in (prior, after):
            return (
                "funding_evidence_unverifiable: Aegis's funding guard "
                f"({live[0]} paid, halted={live[1]}) is neither the guard the evidence "
                f"slot recorded before the settlement ({prior[0]}, {prior[1]}) nor that "
                "guard carried through this one settlement; the accounting cannot be "
                "proved either way, so the record is not written"
            )
        if live == prior and after != prior:
            return (
                "funding_evidence_unverifiable: Aegis's funding guard reads as if the "
                "settlement was never noted, which the production order cannot leave "
                "-- the note persists before the ledger's booking save. The file "
                "contradicts the code's own invariant, and re-noting would fabricate "
                "an accounting the files do not support"
            )
        # The record itself: the payload the uninterrupted run would have
        # written, with the one difference the recovery cannot hide -- its
        # `runner_now_ns` is this start's, not the dead process's. Everything
        # the record is EVIDENCE for -- the inputs, the settlement, the
        # per-settlement economics -- comes from the slot and the row, both
        # verified above; the `ledger_effect` and `position_after` blocks
        # describe the files as they are now, which is their contract on every
        # record; the `risk` block restates the hash the file holds, which is
        # what closes the deferred R1-c finding beside this one.
        equity = ledger.state.last_equity
        if equity is None:
            return (
                "funding_evidence_unverifiable: the ledger holds a booked settlement "
                "and no equity it ever valued, so the record's ledger_effect has "
                "nothing truthful to quote"
            )
        mark = slot.get("risk_mark")
        if mark is not None and "after_hash" in mark:
            if _risk_hash(self.risk) not in (mark["before_hash"], mark["after_hash"]):
                # Record recovery persists the mark before attempting FUNDING.
                # If that append failed, the acknowledged storage HALT can be
                # the only difference from the saved after-state.
                proof = self._risk_before_funding_emergency(mark["at_ns"])
                if (
                    proof is None
                    or self._funding_proof_hash(proof, mark) != mark["after_hash"]
                ):
                    return (
                        "funding_evidence_unverifiable: current Aegis state matches "
                        "neither side of the booked equity mark"
                    )
        if pending_funding_equity_mark(self.risk, ledger):
            problem = self._complete_funding_equity_mark(equity, mark)
            if problem is not None:
                return problem
        elif float(equity) != self.risk.state.equity:
            if is_equity_reconciliation_halt(self.risk.state.halt_reason):
                return self.risk.state.halt_reason
            return (
                "funding_evidence_unverifiable: the carry ledger's equity differs from "
                "Aegis and the evidence slot does not prove an interrupted equity mark"
            )
        from types import SimpleNamespace

        payload = self._funding_payload(
            state,
            settlement,
            flow,
            SimpleNamespace(equity=equity),
            row,
            SimpleNamespace(quantity=quantity, side=PositionSide(str(slot["side"]))),
        )
        minute_ns = int(slot["booked_minute_ms"]) * _MS_TO_NS
        self._append(RecordKind.FUNDING, minute_ns, payload)
        # Retire the slot in the save AFTER the record: a death between the two
        # leaves the next start to find the record and clear the slot, writing
        # nothing else.
        ledger.clear_funding_evidence(instant_ns)
        self._save_ledger()
        logger.warning(
            "RE-EVIDENCED the FUNDING record for the settlement at %d from its "
            "evidence slot: booked by a process that died before the record, "
            "verified against the recorder's row, the booked minute's digests and "
            "the ledger's per-side totals",
            instant_ns,
        )
        return None

    def _recover_committed_funding_mark(
        self, instant_ns: int, recorded: Mapping[str, Any], mark: Mapping[str, Any]
    ) -> str | None:
        """Check the durable journal before letting a booked equity mark retire."""
        state = self.position.ledger.state
        equity = state.last_equity
        before = mark["before_hash"]
        after = mark.get("after_hash")
        risk = recorded.get("risk")
        effect = recorded.get("ledger_effect")
        refusal = (
            "funding_evidence_unverifiable: the committed FUNDING record "
            "does not corroborate the saved equity mark"
        )
        if (
            instant_ns not in state.settled
            or instant_ns not in self.position.booked_settlement_instants()
            or equity is None
            or not isinstance(risk, Mapping)
            or risk.get("hash_policy") != RISK_HASH_POLICY
            or not isinstance(effect, Mapping)
            or effect.get("equity") != str(equity)
        ):
            return refusal
        recorded_hash = risk.get("state_hash")
        proof_risk = self.risk
        live = _risk_hash(proof_risk)
        if live not in (before, after):
            if recorded_hash == live:
                # Record recovery can append under the same acknowledged HALT
                # whose detached proof established the applied equity mark.
                proof = self._risk_before_funding_emergency(
                    mark["at_ns"], before_seq=recorded["seq"]
                )
                if (
                    after is not None
                    and proof is not None
                    and self._funding_proof_hash(proof, mark) == after
                    and float(equity) == self.risk.state.equity
                ):
                    return None
                return refusal
            proof_risk = self._risk_before_funding_emergency(
                mark["at_ns"], after_seq=recorded["seq"]
            )
            if proof_risk is None:
                return refusal
            live = self._funding_proof_hash(proof_risk, mark)
        if live == before:
            if recorded_hash != before or (
                after != before and recorded.get("runner_now_ns") != mark["at_ns"]
            ):
                return refusal
            return self._complete_funding_equity_mark(equity, mark, proof_risk=proof_risk)
        if after is None or live != after or float(equity) != self.risk.state.equity:
            return refusal
        # A normal tick appends before applying the mark. A stalled booking or
        # re-evidenced record can instead quote the already-applied hash.
        return None if recorded_hash in (before, after) else refusal

    def _funding_proof_hash(self, proof: RiskEngine, mark: Mapping[str, Any]) -> str:
        live = _risk_hash(proof)
        after = mark.get("after_hash")
        if after is None or live in (mark["before_hash"], after):
            return live
        # When the mark trips a limit during a persistence HALT, reproduce
        # just the two halt fields on the detached proof engine.
        projected = proof.equity_mark_snapshot(
            self.risk.state.equity, _equity_mark_time(mark["at_ns"])
        )
        return risk_state_hash(
            {
                **proof.snapshot(),
                "halted": projected["halted"],
                "halt_reason": projected["halt_reason"],
            }
        )

    def _risk_before_funding_emergency(
        self, mark_at_ns: int, *, after_seq: int | None = None, before_seq: int | None = None
    ) -> RiskEngine | None:
        """Undo an acknowledged persistence halt on a detached proof engine."""
        state = self.risk.state
        if not state.halted or not state.halt_reason.startswith("persistence_failure: "):
            return None
        for record in self._log_records():
            if (
                record["kind"] != RecordKind.OPERATOR.value
                or (after_seq is not None and record["seq"] <= after_seq)
                or (before_seq is not None and record["seq"] >= before_seq)
            ):
                continue
            operator = record.get("operator")
            if (
                not isinstance(operator, Mapping)
                or operator.get("command") != "resolve-emergency"
                or operator.get("phase") != "requested"
                or operator.get("emergency_state") != emergency.EmergencyState.TRIPPED.value
            ):
                continue
            slots = operator.get("emergency_slots")
            if (
                not isinstance(slots, list)
                or not slots
                or not isinstance(slots[0], Mapping)
                or not isinstance(slots[0].get("failure"), Mapping)
            ):
                continue
            failed = slots[0]
            if after_seq is None:
                # When recovering a missing record, the failure must have
                # been a journal append in recovery at or after the mark time.
                failure = failed["failure"]
                at_ns = failed.get("runner_now_ns")
                if (
                    failure.get("role") != LOG_DIR_NAME
                    or failure.get("operation") != "append"
                    or failed.get("runner_state")
                    not in (RunnerState.RECOVER.value, RunnerState.SELF_CHECK.value)
                    or type(at_ns) is not int
                    or at_ns < mark_at_ns
                ):
                    continue
            trace = emergency.EmergencyTrace(emergency.EmergencyState.TRIPPED, slots=(failed,))
            # The request records the operator's acknowledgement before the
            # reserve is rearmed. The caller has already checked that the
            # reserve needs no further attention, even if completion tore.
            if state.halt_reason == f"persistence_failure: {trace.summary()}":
                proof = RiskEngine(
                    self.risk.limits,
                    clock=no_authoritative_time,
                    check_kill_switch_at_construction=False,
                )
                proof.state = RiskState.from_dict(
                    {**self.risk.snapshot(), "halted": False, "halt_reason": ""}
                )
                return proof
        return None

    def _complete_funding_equity_mark(
        self, equity: Decimal, mark: Mapping[str, Any], *, proof_risk: RiskEngine | None = None
    ) -> str | None:
        marked_at = mark["at_ns"]
        if marked_at > self.clock.now_ns:
            return "funding_evidence_unverifiable: the mark is ahead of the decision clock"
        booked_at = _equity_mark_time(marked_at)
        expected = mark.get("after_hash")
        if expected is not None and expected != risk_state_hash(
            (proof_risk or self.risk).equity_mark_snapshot(float(equity), booked_at)
        ):
            return (
                "funding_evidence_unverifiable: the ledger equity and mark time "
                "do not reproduce the saved Aegis state"
            )
        if expected != mark["before_hash"]:
            self.risk.update_equity(float(equity), now=booked_at)
        return None

    def _unrecorded_settlement_complaint(self) -> str | None:
        """A settled instant whose record nothing can supply, named and refused.

        A ledger with no evidence slot may not re-evidence: writing the record
        would mean inventing its inputs. The one settled instant that may
        lawfully hold no FUNDING record is the one a ``funding_booking_torn``
        resolution re-booked before this build wrote slots -- its completion
        record is the operator's own witness, and it stands as it is.
        """
        ledger = self.position.ledger
        if not ledger.state.settled:
            return None
        recorded: set[int] = set()
        for record in self._log_records():
            if record.get("kind") == RecordKind.FUNDING.value:
                funding = record.get("funding")
                if isinstance(funding, Mapping):
                    try:
                        recorded.add(int(funding["settlement_instant_ns"]))
                    except (KeyError, TypeError, ValueError):
                        pass
            operator = record.get("operator")
            if (
                isinstance(operator, Mapping)
                and operator.get("kind") == "funding_booking_torn"
                and operator.get("phase") == "completed"
            ):
                rebook = operator.get("rebook")
                if isinstance(rebook, Mapping):
                    try:
                        recorded.add(int(rebook["instant_ns"]))
                    except (KeyError, TypeError, ValueError):
                        pass
        missing = sorted(set(ledger.state.settled) - recorded)
        if not missing:
            return None
        return (
            "funding_record_unrecoverable: the carry ledger holds settlement(s) "
            f"{missing} that the decision log holds neither a FUNDING record nor a "
            "funding_booking_torn resolution for, and a ledger written before "
            "chimera.carry-ledger/4 keeps no evidence to rebuild a record from. "
            "Writing one would mean inventing its rate, mark, notional and side, so "
            "the halt stands and the operator adjudicates from the files"
        )

    def _funding_record(self, instant_ns: int) -> Mapping[str, Any] | None:
        """Find the settlement's FUNDING record in the verified log."""
        for record in self._log_records():
            if record.get("kind") != RecordKind.FUNDING.value:
                continue
            funding = record.get("funding")
            if isinstance(funding, Mapping) and funding.get("settlement_instant_ns") == (
                int(instant_ns)
            ):
                return record
        return None

    def _last_funding_totals(self, pending_instant_ns: int) -> tuple[Decimal, Decimal]:
        """The last running totals plus any later, completed legacy re-books."""
        paid = received = ZERO
        counted = {pending_instant_ns}
        settled = self.position.ledger.state.settled
        for record in reversed(list(self._log_records())):
            if record.get("kind") == RecordKind.FUNDING.value:
                funding = record.get("funding")
                if isinstance(funding, Mapping):
                    try:
                        return (
                            paid + Decimal(str(funding["funding_paid_total"])),
                            received + Decimal(str(funding["funding_received_total"])),
                        )
                    except (KeyError, TypeError, ValueError, ArithmeticError):
                        continue
            operator = record.get("operator")
            if (
                record.get("kind") != RecordKind.OPERATOR.value
                or not isinstance(operator, Mapping)
                or operator.get("kind") != "funding_booking_torn"
                or operator.get("phase") != "completed"
            ):
                continue
            rebook = operator.get("rebook")
            if not isinstance(rebook, Mapping):
                continue
            try:
                instant = int(rebook["instant_ns"])
                flow = Decimal(str(rebook["cash_flow"]))
            except (KeyError, TypeError, ValueError, ArithmeticError):
                continue
            if instant not in settled or instant in counted or not flow.is_finite():
                continue
            counted.add(instant)
            paid += max(-flow, ZERO)
            received += max(flow, ZERO)
        return paid, received

    def self_check(self, *, allow_dirty: bool = False) -> str | None:
        """Section 8.1's SELF_CHECK row. Returns a reason, or None if sound.

        The source-identity check is the one `--allow-dirty` may skip, and only
        for a soak: a campaign whose records are evidence may not be produced by
        a working tree nobody can reconstruct.
        """
        if not allow_dirty and self.software.get("dirty"):
            return (
                "source_identity: the working tree is dirty and this is not a soak run. "
                "A campaign's records name the revision that produced them"
            )
        if allow_dirty and self.config.profile.value == "CAMPAIGN":
            return (
                "allow_dirty was requested for a CAMPAIGN profile. --allow-dirty is for "
                "soak runs, whose records are operational rather than evidence"
            )
        try:
            self.position.spot.store.state  # noqa: B018 - loadable is the assertion
            self.position.perp.store.state  # noqa: B018
        except Exception as exc:  # pragma: no cover - defensive
            return f"store_error: {exc}"
        if self.position.ledger.disputed:
            return f"dispute: {self.position.ledger.disputed}"
        return self._ledger_regression

    def _ledger_regressed_against_the_log(self) -> str | None:
        """Refuse a carry ledger that holds LESS than the log already committed.

        ``fees`` and ``slippage`` are cumulative and can only rise:
        `HedgedPosition._reconcile_ledger` disputes ``{leg}_ledger_regressed``
        rather than book a negative fee, and a measured slippage is an absolute
        difference. Every write order in this runner puts the ledger on disk
        BEFORE the record that quotes it, so "the file is ahead of the log" is
        the ordinary crash window and "the file is BEHIND the log" is not
        reachable by any crash at all. It means the ledger was deleted,
        truncated, restored from an older copy, or replaced by a placeholder.

        Read literally that state is section 9.3's ``LOG_BEHIND_STATE``, and
        `_state_ahead_of_log` used to report it as one -- so a DELETED
        `carry_ledger.json` produced a RECOVERY record saying "the state files
        were written and the record was not", which is false, excluded a minute
        from the parity evidence for a crash that never happened, and then let
        the campaign continue READY against a ledger that had started again at
        full capital. The next `ledger_effect` then reported a campaign that had
        never traded: exactly F16's harm, reached without the file being corrupt.

        This runs in SELF_CHECK, which is before RECOVER, so the halt happens
        instead of the recovery rather than after it.

        ``net_funding`` and ``realised`` are deliberately not compared: both are
        signed and may legitimately fall. But the funding history is still
        checked, from a different block. ``funding_paid`` and
        ``funding_received`` are accumulated separately and each only rises --
        `CarryLedger.book_funding` adds a positive flow to one and the negation
        of a negative flow to the other -- and every FUNDING record carries both
        as ``funding_paid_total`` and ``funding_received_total``. Checking only
        the `ledger_effect` block left exactly the harm above reachable for a
        ledger restored to before a settlement: fees and slippage matched, the
        guard passed, and the false ``LOG_BEHIND_STATE`` recovery and its false
        minute exclusion were written after all.
        """
        ledger = self._ledger_for_read().state
        sources = (
            (
                self._last_block("ledger_effect"),
                (("fees", ledger.fees), ("slippage", ledger.slippage)),
            ),
            (
                self._last_block("funding"),
                (
                    ("funding_paid_total", ledger.funding_paid),
                    ("funding_received_total", ledger.funding_received),
                ),
            ),
        )
        for block, fields in sources:
            if block is None:
                continue
            for field_name, held in fields:
                recorded = block.get(field_name)
                if recorded is None:
                    continue
                try:
                    committed = Decimal(str(recorded))
                except (InvalidOperation, ValueError, TypeError):
                    # A malformed block is the decision log's problem, not this
                    # check's; `reports` refuses the day and says so precisely.
                    continue
                if held < committed:
                    return (
                        f"ledger_behind_log: the carry ledger holds {field_name}={held} "
                        f"and the log already committed {field_name}={committed}. A "
                        "cumulative accumulator cannot fall, and every save precedes the "
                        "record that quotes it, so no crash produces this. The ledger has "
                        "been deleted, truncated or replaced. Restore it from a copy taken "
                        "AFTER the log's last such record -- an older copy will be refused "
                        "here again (docs/demo_runbook.md, section 6)"
                    )
        return None

    # ------------------------------------------------------------------
    # section 9.3: what a crash left behind, and what may be done about it
    # ------------------------------------------------------------------
    def _journal_anchor_problem(self, verification: ChainVerification) -> str | None:
        """Check continuity before repairing a torn tail or opening a writer."""
        if verification.is_forged:
            return None  # The existing log-forgery refusal handles this case.
        anchor = self.last_record_hash
        if anchor:
            if anchor == verification.last_record_hash or any(
                record["record_hash"] == anchor for record in self._log_records()
            ):
                return None
            return (
                f"journal_anchor_mismatch: runner_state.json names {anchor}, which is "
                "absent from the verified journal prefix"
            )
        if self.cursor.last_minute_processed is not None or any(
            record["kind"] in self._FINISHING_KINDS for record in self._log_records()
        ):
            return (
                "runner_state_unanchored: runner_state.json has no saved journal anchor "
                "for completed minutes"
            )
        return None

    def _triage_log(self, verification: ChainVerification | None = None) -> "_Recovery | None":
        """What a crash left behind, decided BEFORE anything is appended.

        Returns None when there is nothing to recover. Otherwise a
        :class:`_Recovery` naming what was found; ``recoverable`` is False only
        for a forgery.

        Three things have to happen here rather than later, and each of them was
        wrong when they happened later:

        * **The torn tail is repaired first.** Opening the log for writing
          refuses a tail that does not verify, so a repair attempted after the
          first append never runs.
        * **The persisted chain head is read before it moves.**
          :meth:`_append` assigns ``self.last_record_hash``, so a comparison made
          after the STARTUP record compares that record against itself.
        * **The store and ledger are compared against the log before
          ``reconstruct()``**, because that is the only moment at which the two
          sides can still disagree about the crash.

        Section 9.3 names one cause and this build names four, because four are
        distinguishable and only one of them is section 9.3's. ``LOG_BEHIND_STATE``
        keeps section 9.3's meaning -- the state files are on disk and the record
        is not. ``LOG_AHEAD_OF_STATE`` is the opposite window, which this runner
        used to report under section 9.3's name; the inverted label is replaced
        rather than redefined. ``TORN_TAIL`` is a crash between the write and the
        ``fsync``, and ``LOG_FORGED`` is a complete record that is wrong, which no
        crash produces and nothing here repairs.
        """
        root = self.state_dir / LOG_DIR_NAME
        persisted_head = self.last_record_hash
        if verification is None:
            verification = verify_log(root)
        if verification.is_forged:
            return _Recovery(
                cause=RecoveryCause.LOG_FORGED,
                reason=(
                    "log_forged: a complete decision record does not verify "
                    f"({verification.summary()}). A crash cannot produce one, so it is "
                    "not repaired, not truncated and not continued past"
                ),
                recoverable=False,
            )

        cause: RecoveryCause | None = None
        detail = ""
        repaired_bytes = 0
        if verification.is_torn:
            try:
                repair = recover_tail(self.state_dir)
            except Exception as exc:
                # R1-i: the repair is a write, and a disk that refuses it is a
                # persistence failure rather than a reason to continue.
                cause = exc if isinstance(exc, OSError) else exc.__cause__
                if isinstance(cause, OSError):
                    raise PersistenceFailure(
                        LOG_DIR_NAME, "repair", errno_name(cause)
                    ) from exc
                raise
            repaired_bytes = repair.truncated_bytes
            cause = RecoveryCause.TORN_TAIL
            detail = (
                f"{repaired_bytes} unterminated byte(s) removed from "
                f"{repair.path.name if repair.path else 'the log'} and preserved beside "
                "it; the record they would have formed was never committed"
            )
            verification = verify_log(root)

        tail = verification.last_record_hash or ""
        if cause is None and persisted_head and tail != persisted_head:
            # Only when nothing else was found. A torn tail leaves the head
            # disagreeing too, and reporting that as LOG_AHEAD_OF_STATE would
            # lose the truncation -- the more specific cause, and the one whose
            # bytes were removed.
            cause = RecoveryCause.LOG_AHEAD_OF_STATE
            detail = (
                f"the log's tail is {tail} and the runner state names {persisted_head}. "
                "The saved head is in the verified chain, so the log is ahead of the state"
            )
        elif cause is None:
            behind = self._state_ahead_of_log()
            if behind:
                cause = RecoveryCause.LOG_BEHIND_STATE
                detail = (
                    f"{behind} The state files were written and the record was not, so "
                    "the log is behind the state"
                )

        if cause is None:
            return None
        committed = self._last_record_minute()
        completed = None
        reconciled = None
        if (
            cause in (RecoveryCause.LOG_AHEAD_OF_STATE, RecoveryCause.TORN_TAIL)
            and persisted_head
            and persisted_head != tail
        ):
            completed, reconciled = self._recoverable_suffix(persisted_head)
        if completed is not None and (
            committed is None
            or committed[1] not in self._FINISHING_KINDS | self._MID_MINUTE_KINDS
        ):
            # A failed restart can leave operational records after the last
            # completed minute while the persisted cursor still lags it.
            processed = self.cursor.last_minute_processed
            if processed is None or completed[0] > processed:
                committed = completed[0], completed[1], True
        return _Recovery(
            cause=cause,
            reason=detail,
            recoverable=True,
            truncated_bytes=repaired_bytes,
            records_verified=verification.records,
            # The chain head is adopted from the log, which is the file that
            # actually holds the records; the state file is the one that lagged.
            adopted_head=tail,
            committed_minute_ms=None if committed is None else committed[0],
            committed_minute_kind="" if committed is None else committed[1],
            committed_minute_decided=False if committed is None else committed[2],
            completed_suffix_minute_ms=None if completed is None else completed[0],
            reconciled_suffix_minute_ms=reconciled,
        )

    def _ledger_state_complaint(self) -> str:
        """Why the ledger may not speak, in the words that fit its actual state."""
        ledger = self._ledger_for_read()
        if self._inspection_ledger_unreadable:
            return (
                "UNREADABLE -- it could not be read: " f"{self._inspection_ledger_complaint}"
            )
        if ledger.outcome is LoadOutcome.UNREADABLE:
            # No path here: every caller has already named the file.
            return f"UNREADABLE -- it could not be read: {ledger.disputed}"
        return self._ledger_regression or "it may not speak for this campaign"

    def _ledger_may_speak(self) -> bool:
        """Whether this ledger object is entitled to be persisted or quoted.

        The question is not how the file was FOUND. It is whether this object
        holds at least what the decision log has already committed -- which is
        exactly what `_ledger_regressed_against_the_log` decides -- plus the
        separate case of a file that could not be parsed at all.

        An earlier version of this asked `outcome`, and the proxy was wrong in
        both directions.

        * A ledger **restored from an older copy** loads `LOADED`, so it passed.
          SELF_CHECK refused it, but `tools/demo_run.py` runs `start()` and then
          `flatten` regardless -- which is what the runbook tells an operator to
          do during a halt -- and that flatten persisted the stale file and
          quoted it into an OPERATOR record. The log's newest block then equalled
          the stale file, the guard passed on the next start, and `resume`
          released the campaign. Fees appear to catch up because
          `_reconcile_ledger` re-derives them from the executors' accumulators;
          slippage has no accumulator anywhere else, so it stays understated for
          the rest of the campaign and the log's cumulative series goes
          backwards.
        * A campaign that **ticked but never traded** commits blocks whose fees
          and slippage are zero. Deleting its ledger left `outcome` MISSING with
          a committed block present, so the proxy refused -- but nothing had been
          paid and there was nothing to protect. `_save_ledger` then skipped,
          `_ledger_effect` raised out of `tick()` with no HALT record, and the
          CLI showed a traceback. The guard itself is right about that case:
          `0 < 0` is false, so there is no regression to refuse.

        Asking the guard directly makes the two agree by construction.

        **Precomputed, deliberately.** The value is taken in `__init__` from the
        ledger as loaded, and `self_check` refuses on the very same value -- so
        the halt and the mute are one decision, not two that agree. See
        `_ledger_regression` there for why the moment matters.
        """
        return (
            not self._inspection_ledger_unreadable
            and self._ledger_for_read().outcome is not LoadOutcome.UNREADABLE
            and self._ledger_regression is None
        )

    def _save_ledger(self) -> None:
        """Persist the carry ledger, unless it is the placeholder for a damaged one.

        `CarryLedger.save` refuses an UNREADABLE ledger outright, which is right:
        writing the placeholder back would replace the only record of the
        campaign's cash with one saying it never traded. But that refusal is a
        `LedgerError`, and on the operator paths it fired AFTER
        `emergency_reduce` had already moved both legs and BEFORE the OPERATOR
        record -- so the command that the runbook tells an operator to reach for
        ended in a traceback with the position changed and nothing written down,
        which is the same shape as the defect the refusal was added to prevent.

        There is nothing to persist for a ledger that holds no real state, so
        skipping is not a loss; the dispute is already on the position and the
        record still gets written. The damaged bytes stay on disk either way.
        """
        if not self._ledger_may_speak():
            logger.warning(
                "Carry ledger at %s is not entitled to speak for this campaign (%s); "
                "not persisting this object. Writing it would replace what the campaign "
                "did with a ledger that holds less than the log already committed.",
                self.position.ledger.path,
                self._ledger_regression or "the file could not be read",
            )
            return
        self.position.ledger.save()

    def _require_recordable(self, command: str) -> int:
        """The instant to record with, or a refusal that has changed nothing.

        Both halves of "can this be written down" belong before the first
        mutation, and checking only one of them is how this went wrong twice.
        `DecisionLog.open` verifies the tail and refuses a torn one -- and the
        CLI never runs `start()`, so triage never repairs it -- while `append`
        refuses a ``runner_now_ns`` that precedes the tail's. An operator command
        that saved a store and cleared Aegis's dispute and only THEN discovered
        either has done the one thing section 8.3 forbids: changed the safety
        state with nothing in the log to say who did it or why.

        Raising :class:`RunnerError` is part of the contract, not incidental:
        ``tools/demo_run.py`` catches that and nothing else, so a
        ``RunnerClockError`` or ``DecisionLogError`` escaping here reaches the
        operator as a traceback.
        """
        try:
            now_ns = self.clock.now_ns
            log = self.log
        except Exception as exc:  # RunnerClockError, DecisionLogError, and kin
            raise RunnerError(
                f"{command} cannot be recorded ({exc}). Changing state that no record "
                "explains is worse than not changing it, so nothing has been changed."
            ) from exc
        if log.last_runner_now_ns is not None and now_ns < log.last_runner_now_ns:
            raise RunnerError(
                f"{command} cannot be recorded: the runner clock is at {now_ns} and the "
                f"log's last record is at {log.last_runner_now_ns}, so the record would "
                "be refused as moving the clock backwards. Nothing has been changed."
            )
        return now_ns

    def _last_record_minute(self) -> tuple[int, str, bool] | None:
        """Return the committed minute and whether it already had a decision.

        ``decided`` is whether a record that FINISHES a minute (DECISION,
        INCOMPLETE_STATE, SKIPPED_STALE) for that same minute came before it in
        the same day file. R1-f's stall tick appends a FUNDING or a
        LIQUIDATION_TOUCH for the last processed minute after its DECISION, so a
        mid-minute kind at the tail does not by itself mean an undecided minute.

        A restart can append STARTUP or RECOVERY and die before saving state.
        Look past those records for a reconciliation directly chaining from
        the saved head for the still-pending minute.
        """
        from chimera.demo.decision_log import day_files, read_records

        restart_kinds = {RecordKind.STARTUP.value, RecordKind.RECOVERY.value}
        newest: tuple[str, str, bool] | None = None
        for path in reversed(day_files(self.state_dir / LOG_DIR_NAME)):
            last: tuple[str, str, bool] | None = None
            last_before_restart: tuple[str, str, bool] | None = None
            previous_hash = None
            finished: set[str] = set()
            for record in read_records(path):
                minute = record.get("minute")
                if isinstance(minute, str) and minute:
                    kind = str(record.get("kind", ""))
                    last = (minute, kind, minute in finished)
                    if kind not in restart_kinds:
                        last_before_restart = last
                        previous_hash = record.get("prev_hash")
                    if kind in self._FINISHING_KINDS:
                        finished.add(minute)
            if newest is None and last is not None:
                newest = last
                if last[1] not in restart_kinds:
                    break
            if last_before_restart is not None:
                if (
                    last_before_restart[1:] == (RecordKind.RECONCILIATION.value, False)
                    and previous_hash == self.last_record_hash
                ):
                    stamp = datetime.fromisoformat(last_before_restart[0])
                    if int(stamp.timestamp() * 1000) == self.cursor.next_minute_ms():
                        newest = last_before_restart
                break
        if newest is None:
            return None
        stamp, kind, decided = newest
        return int(datetime.fromisoformat(stamp).timestamp() * 1000), kind, decided

    def _recoverable_suffix(self, anchor: str) -> tuple[tuple[int, str] | None, int | None]:
        """Find completed minutes and reconciliation after the verified saved head."""
        past_anchor = False
        completed: tuple[int, str] | None = None
        reconciled: int | None = None
        for record in self._log_records():
            if not past_anchor:
                past_anchor = record["record_hash"] == anchor
                continue
            minute = record.get("minute")
            if not isinstance(minute, str) or not minute:
                continue
            kind = record["kind"]
            if kind in self._FINISHING_KINDS:
                ms = int(datetime.fromisoformat(minute).timestamp() * 1000)
                if completed is None or ms > completed[0]:
                    completed = ms, kind
            elif kind == RecordKind.RECONCILIATION.value:
                ms = int(datetime.fromisoformat(minute).timestamp() * 1000)
                if reconciled is None or ms > reconciled:
                    reconciled = ms
        return completed, reconciled

    #: The kinds that finish a minute: its last word, written once it is decided.
    _FINISHING_KINDS = frozenset(
        {
            RecordKind.DECISION.value,
            RecordKind.INCOMPLETE_STATE.value,
            RecordKind.SKIPPED_STALE.value,
        }
    )

    #: The kinds a minute can be left in the MIDDLE of, and only those.
    #:
    #: Each is appended for minute M *before* `mark_processed(M)`, so a log
    #: ending on one says the minute was started and never decided.
    #:
    #: Defined as the exception rather than the rule, and that direction is the
    #: point. The first version of this named the three kinds that DO finish a
    #: minute and treated everything else as unfinished -- which swept in HALT,
    #: STARTUP, SHUTDOWN, OPERATOR, RESUME and RECOVERY. None of those is a
    #: minute's record at all: they are stamped with `_minute_ns()`, the last
    #: minute already PROCESSED, whose DECISION is committed. A crash between
    #: `_append(HALT)` and `save_state` therefore excluded a decided minute from
    #: the parity comparison and dropped its DECISION with it -- exactly the harm
    #: `EXCLUDING_RECOVERY_CAUSES` refuses LOG_AHEAD_OF_STATE to avoid. Listing
    #: the exceptions means an unlisted kind defaults to "nothing was lost",
    #: which is the direction that never silently drops evidence.
    _MID_MINUTE_KINDS = frozenset(
        {
            RecordKind.FUNDING.value,
            RecordKind.RECONCILIATION.value,
            RecordKind.LIQUIDATION_TOUCH.value,
        }
    )

    def _minute_was_finished(self, triage: "_Recovery") -> bool:
        """Whether the log's tail leaves its minute finished.

        True for a tail that finished the minute (DECISION, INCOMPLETE_STATE,
        SKIPPED_STALE) and true for a tail that is not a minute's record at all
        (HALT, STARTUP, SHUTDOWN, OPERATOR, RESUME, RECOVERY, FEED_STALLED,
        FEED_RESUMED) -- in both cases there is nothing to exclude.

        Also true for a mid-minute kind whose minute the log had ALREADY
        decided. R1-f's stall tick books a late settlement row, or records a
        liquidation touch, against the last processed minute after that minute's
        DECISION; such a tail says nothing about an undecided minute. A tick's
        own FUNDING always precedes its minute's DECISION, so that case is
        unchanged.
        """
        return (
            triage.committed_minute_kind not in self._MID_MINUTE_KINDS
            or triage.committed_minute_decided
        )

    def _affected_minute_ms(self, triage: "_Recovery") -> int | None:
        """The minute the crash actually left in doubt.

        Not ``last_minute_processed``, which is what this used to be and is the
        last minute that COMPLETED. ``mark_processed`` runs before ``_append``
        and ``save_state`` runs after it, so a crash anywhere in that window
        leaves the persisted cursor naming the previous minute. Excluding that
        one from the parity comparison dropped a minute whose record is
        committed, complete and comparable -- the exact harm
        :data:`EXCLUDING_RECOVERY_CAUSES` refuses ``LOG_AHEAD_OF_STATE`` to avoid
        -- while the minute the crash really touched was left in and diverged.

        For ``LOG_AHEAD_OF_STATE`` the log itself holds the answer, so it is read
        rather than derived: the committed record's own minute -- whether or not
        that record FINISHED the minute. See :meth:`_minute_was_finished`: a tail
        of FUNDING, RECONCILIATION or LIQUIDATION_TOUCH means the minute was
        started and never decided, and that minute is still the affected one.
        """
        if triage.cause is RecoveryCause.LOG_AHEAD_OF_STATE:
            if triage.committed_minute_ms is not None:
                return triage.committed_minute_ms
        return self.cursor.next_minute_ms()

    def _write_recovery(self, triage: "_Recovery") -> None:
        """Section 9.3's RECOVERY record, written once the log is appendable."""
        if triage.adopted_head:
            self.last_record_hash = triage.adopted_head
        if (
            triage.cause is RecoveryCause.TORN_TAIL
            and triage.completed_suffix_minute_ms is not None
        ):
            # Repair removed only the torn bytes. The earlier completed minute
            # still belongs to the verified prefix and must not run again.
            self.cursor.mark_processed(triage.completed_suffix_minute_ms)
        affected = self._affected_minute_ms(triage)
        # Whether the tail FINISHED its minute decides what may be claimed about
        # it. A DECISION (or INCOMPLETE_STATE, or SKIPPED_STALE) is the minute's
        # last word, so nothing is excluded and the cursor moves past it. A
        # FUNDING, RECONCILIATION or LIQUIDATION_TOUCH tail is not: those are
        # appended for minute M before `mark_processed(M)`, so the minute holds
        # part of its evidence and no decision. Re-deciding it would append a
        # SECOND record of that kind for the minute, so the cursor still moves --
        # and the minute is then excluded, because half a minute's evidence is
        # what section 9.3's exclusion is for. Advancing without excluding was a
        # silent hole: the minute vanished from the campaign with nothing saying
        # so, and the replay's DECISION for it came back as an unexplainable
        # `replay_only`.
        finished = self._minute_was_finished(triage)
        # R1-i: only a MINUTE's record says its minute was processed. A tail of
        # a kind that is not a minute's record at all -- STARTUP, HALT,
        # OPERATOR, RECOVERY, ... -- is stamped `_minute_ns()`, which on a
        # campaign that has decided nothing is the NEXT, undecided minute, so
        # adopting it skipped that minute for ever (found by the crash harness:
        # a kill inside the first STARTUP append of an operator command).
        minute_record = triage.committed_minute_kind in (
            self._FINISHING_KINDS | self._MID_MINUTE_KINDS
        )
        adopted_reconciliation = (
            triage.cause in (RecoveryCause.LOG_AHEAD_OF_STATE, RecoveryCause.TORN_TAIL)
            and triage.committed_minute_kind == RecordKind.RECONCILIATION.value
            and affected is not None
            and affected == triage.committed_minute_ms
        )
        if adopted_reconciliation and (
            self.last_reconcile_minute_ms is None or affected > self.last_reconcile_minute_ms
        ):
            self.last_reconcile_minute_ms = affected
        reconciled = triage.reconciled_suffix_minute_ms
        if reconciled is not None and (
            self.last_reconcile_minute_ms is None or reconciled > self.last_reconcile_minute_ms
        ):
            self.last_reconcile_minute_ms = reconciled
        if affected is not None and (
            adopted_reconciliation
            or (triage.cause is RecoveryCause.LOG_AHEAD_OF_STATE and minute_record)
        ):
            # The record for this minute is committed and complete; only the
            # state file naming it was lost. Leaving the cursor behind it made
            # `catch_up` decide the minute a second time, so the log ended up
            # holding TWO DECISION records for one minute -- one saying the
            # position opened and one, from a now-flat re-decision, saying it did
            # not. That is evidence corruption, and parity reported it as an
            # unexplainable `live_only` record. Adopting the log's minute is the
            # same choice as adopting the log's chain head, for the same reason:
            # the log is the file that actually holds the records.
            self.cursor.mark_processed(affected)
        minute_ns = int(affected) * _MS_TO_NS if affected is not None else self._minute_ns()
        self._append(
            RecordKind.RECOVERY,
            minute_ns,
            {
                "recovery": {
                    "cause": triage.cause.value,
                    "detail": triage.reason,
                    "affected_minute": iso_minute(minute_ns),
                    "truncated_bytes": triage.truncated_bytes,
                    "records_verified": triage.records_verified,
                    # Section 9.3: "the affected minute is excluded from the
                    # campaign's evidence and counted in the monthly report".
                    #
                    # Null for LOG_AHEAD_OF_STATE, and that is the whole point of
                    # separating the causes. There the record WAS committed and
                    # is complete, canonical and correctly linked, so there is
                    # nothing to exclude and excluding it would drop real
                    # evidence -- which is exactly why
                    # `tools/replay_parity.py::EXCLUDING_RECOVERY_CAUSES` leaves
                    # that cause out. Writing a minute here that the parity tool
                    # then declines to read would be two files disagreeing about
                    # what this campaign excluded.
                    #
                    # Null for every R1-c cause too, and for the same reason
                    # read the other way round: those findings are about the
                    # state FILE and no minute was left part-recorded, so there
                    # is no minute to exclude. See
                    # `CAUSES_WITHOUT_AN_AFFECTED_MINUTE`.
                    "evidence_excluded_minute": (
                        None
                        if triage.cause in CAUSES_WITHOUT_AN_AFFECTED_MINUTE
                        or triage.cause in R1I_RECOVERY_CAUSES
                        or (triage.cause is RecoveryCause.LOG_AHEAD_OF_STATE and finished)
                        else iso_minute(minute_ns)
                    ),
                    # Null above means "nothing was lost". This says which of the
                    # two LOG_AHEAD_OF_STATE shapes it was, so a reader never has
                    # to infer it from the absence of a field.
                    "minute_finished": finished,
                    **(
                        {"risk_continuity": dict(triage.risk_continuity)}
                        if triage.risk_continuity is not None
                        else {}
                    ),
                    **(dict(triage.extra) if triage.extra is not None else {}),
                },
                "veto_or_rejection": {
                    "stage": "recovery",
                    "label": triage.cause.value.lower(),
                    "detail": triage.reason,
                },
            },
        )
        self.save_state()
        logger.warning("Runner RECOVERED: %s: %s", triage.cause.value, triage.reason)

    def _risk_continuity_stands(self, triage: "_Recovery | None") -> bool:
        """Whether R1-c's load-time finding is this start's to act on.

        False for every ordinary start, because there is no finding.

        False also for the one finding section 9.3 can explain. A
        ``RISK_STATE_MISMATCH`` is the hash the log last restated against the
        hash the file holds, and a process killed between an Aegis mutation and
        the record that would have restated it leaves exactly that -- a
        `risk.json` genuinely AHEAD of the log, which
        `chimera.demo.risk_continuity.RiskContinuity.crash_could_explain` sets
        out. When `_triage_log` has found that crash the runner already has a
        name for it, a RECOVERY record for it and a way forward from it; adding
        an unclearable continuity halt on top would take a recovery section 9.3
        grants away, and would report one crash as two findings. The more
        specific cause wins, which is the same rule `_triage_log` applies
        between TORN_TAIL and LOG_AHEAD_OF_STATE.

        The deferral is narrow on purpose. It applies to that one fault, and
        only when a crash was really found: a swapped or stale `risk.json` on a
        campaign whose log and state agree about where it is has no crash to
        hide behind, and is reported. And the three faults a crash cannot
        produce -- an absent file, an unreadable one, a pre-schema one -- are
        never deferred, whatever the triage found.

        False also for the crash windows `_triage_log` structurally cannot see:
        a kill between an Aegis-only persist and the record that would restate
        it moves nothing `_triage_log` compares -- no store, no ledger
        accumulator, no chain head -- so triage returns `None` and the check
        above never fires. `RiskContinuity.crash_transition` is the proof for
        those instead of a trace of some OTHER file, and it is deliberately
        narrow: a bare halt, a kill-switch halt or mirror, or a same-day
        `update_equity` (with or without the halt it raises) persisted before
        its `HALT` or `DECISION`. It is non-empty only when reverting exactly
        the fields that window writes reproduces the log's own FULL hash, and,
        for the equity window, the real `update_equity` replayed on that prior
        reproduces the file and the carry ledger holds the same equity. R1-i
        adds the day roll, the new peak and the first minute to the equity
        window, and the `exposure` and `funding` windows; see
        `chimera.demo.risk_continuity._crash_transition`.
        """
        verdict = self._risk_continuity
        if not verdict.disputed:
            return False
        if self._position is not None:
            state = self._position.ledger.state
            slot = state.funding_evidence
            if slot is not None and slot["instant_ns"] in state.settled:
                mark = slot.get("risk_mark")
                if (
                    mark is not None
                    and "after_hash" in mark
                    and self._funding_record(slot["instant_ns"]) is None
                    and _risk_hash(self.risk) not in (mark["before_hash"], mark["after_hash"])
                ):
                    return True
        if verdict.crash_transition:
            return False
        return not (verdict.crash_could_explain and triage is not None)

    def _write_risk_continuity_recovery(self) -> None:
        """Canonical R1-c's RECOVERY record, written once per finding.

        Nothing to write when the load-time verdict found no dispute, which is
        every ordinary start.

        **Once per finding, not once per restart.** A disputed campaign cannot
        run, so it is restarted -- by an operator looking at it, by a service
        manager, by a `resolve` that has to `start()` first -- and a record per
        restart would bury the finding in copies of itself. The verdict carries
        `already_recorded`, which is true when the verified log already holds
        this same finding and nothing has restated the risk state since; see
        `chimera.demo.risk_continuity._already_recorded` for why both halves are
        needed. The HALT record each of those restarts writes is unchanged: that
        is the existing treatment of every repeated halt, R1-b's equity dispute
        included, and R1-c does not quietly alter it.

        Not written when the verdict is not trustworthy enough to be this
        campaign's: `_triage_log` refuses a forged log before this line is
        reached (`start()` returns on the unrecoverable triage), so a log whose
        complete records do not verify halts on `LOG_FORGED` and does not also
        get an R1-c record derived from it.
        """
        verdict = self._risk_continuity
        if verdict.already_recorded or verdict.fault is None:
            return
        self._write_recovery(
            _Recovery(
                cause=RecoveryCause(verdict.fault.value),
                reason=verdict.detail,
                recoverable=True,
                records_verified=verdict.history.records,
                risk_continuity=verdict.record_block(),
            )
        )

    # ------------------------------------------------------------------
    # R1-i: the emergency record, and operator actions left unfinished
    # ------------------------------------------------------------------
    def _interrupted_touch(self) -> int | None:
        """The minute of a liquidation touch whose flatten never finished, or None.

        Section 6.7's sequence is: ``LIQUIDATION_TOUCH`` appended, Aegis halted,
        both legs reduced, the ledger saved, and its own ``HALT`` (reason
        ``liquidation_touch: ...``) appended. A touch record with no such HALT
        after it is a process that died between the record and the end of the
        flatten -- the position the touch decided to close may still be open,
        one leg or both.
        """
        touched: int | None = None
        for record in self._log_records():
            kind = record.get("kind")
            if kind == RecordKind.LIQUIDATION_TOUCH.value:
                block = record.get("liquidation")
                stamp = block.get("touched_minute") if isinstance(block, Mapping) else None
                stamp = stamp or record.get("minute")
                touched = int(datetime.fromisoformat(str(stamp)).timestamp() * 1000)
            elif kind == RecordKind.HALT.value:
                # Only the touch's OWN halt ends its sequence. Any other halt in
                # between -- a restart halting on a persistence failure, on a
                # dispute -- leaves the flatten exactly as unfinished as it was.
                veto = record.get("veto_or_rejection")
                detail = veto.get("detail", "") if isinstance(veto, Mapping) else ""
                if str(detail).startswith("liquidation_touch"):
                    touched = None
        return touched

    def _complete_interrupted_touch(self, touched_ms: int) -> RunnerState:
        """R1-i: finish the section 6.7 flatten a crash interrupted, then halt.

        The touch was decided and recorded; only its flatten was cut short. It is
        completed exactly as `_liquidation_check` would have completed it --
        against the touched minute's own recorded book, perpetual first, the
        ledger reconciled to what the legs now hold, and the same ``HALT`` with
        its ``ledger_effect`` -- so the campaign reaches the state an
        uninterrupted run reaches. It can only reduce: `emergency_reduce` sends
        reduce-only orders, and nothing opens. A store that could not be read
        is left to `reconstruct` to dispute instead.

        Not every interrupted flatten can be finished. The touched minute's own
        row can be unusable -- the process that died mid-flatten was also the
        one writing it, and its perpetual row can land with no book to fill
        against and no mark to value the leg with. The flatten then closes
        what it can (the spot leg, on the spot book that did arrive) and the
        perpetual stays open on a minute `valuation_mark` refuses, the same
        predicate section 6.7's own check answers `liquidation_unknown` with.
        That state is preserved as it stands, not completed by fiat and not
        valued at the close: the fees, slippage and realised PnL the closed
        leg really incurred are booked (the reconcile inside `emergency_reduce`
        has already booked them) and persisted -- a `ValuationUnknown` raised
        out of the restart would lose them -- the touched minute does not
        value the still-held perpetual leg, the ledger keeps its LAST RELIABLE
        equity, the last mark a complete minute valued, and Aegis is told
        nothing newer HERE. A settlement row a later minute can value may
        still move that equity: the funding booking marks the position at its
        own minute's mark, which is the runbook's rule -- the next minute
        able to value the position marks it -- and the halt's
        ``ledger_effect`` is built after the booking, so it carries whatever
        equity the ledger genuinely holds. The halt reason deliberately does
        NOT begin ``liquidation_touch``, so `_interrupted_touch` keeps finding
        the touch and no later restart mistakes a partial close for the
        completed sequence. The asymmetric close is itself a finding the save
        persists: every later start stops on it (`self_check`) before this
        recovery can run again, so no cost is ever booked twice, and a
        resolve that clears the dispute re-enters a branch that books
        nothing new -- the leg that closed is flat, and the leg that did not
        closes nothing against a book that is still not there.

        The other unfinished shape is a leg left open on a minute that CAN
        price it -- the perpetual closed, the spot order refused on a spot book
        that did not arrive. The valuation rules are not the thing at fault
        there, so they are kept: the remaining leg is marked exactly as the
        completed path marks -- the spot at its close, the perpetual at its
        mark -- and Aegis is told the same equity, SO LONG AS the ledger
        that would carry the mark is one whose own history is not in
        question. A standing dispute other than the asymmetric close this
        branch is for -- a ``*_ledger_regressed``, whose reconcile just
        aborted -- refuses the mark as well: its cash and booked position
        still describe the pre-close world, so both files keep the last
        equity genuinely valued and the executed close stays in the
        executor's accounting, where the dispute says the authority is. What
        changes is the CLAIM alone: the halt says the flatten is unfinished
        and the journal never declares a liquidation completed while a leg is
        still open, whatever the minute's mark is worth.

        That admission condition is ONE condition, and it governs the
        completed shape too: a flatten whose legs both reached flat may still
        leave the ledger unable to book them -- its reconcile aborted on a
        ``*_ledger_regressed`` -- and marking on top of an unbooked close
        would displace the last reliable valuation with a chimera of
        pre-close cash and a booked margin for a position the stores no
        longer hold. Neither the ledger's mark nor Aegis is told an equity
        then; the dispute is saved for the next start to stop on, and the
        close stays in the executor's accounting. The halt NAMES that dispute
        rather than claiming the completion: the legs are flat and the
        record's ``position_after`` says so, but a halt reason that began
        ``liquidation_touch`` would close the touch's own sequence in the log
        with a claim the ledger's dispute contradicts.

        A settlement owed across the touch is booked before the halt's
        ``ledger_effect`` is built, so the block the record carries describes
        the ledger as the booking saved it -- its funding and equity include
        the settlement -- and never quotes less than the file holds.
        """
        if any(
            executor.store.outcome is StoreLoadOutcome.UNREADABLE
            for executor in (self.position.spot, self.position.perp)
        ):
            outcome = self.position.reconstruct()
            return self._halt(f"dispute: {outcome.detail}")
        state = self.cursor.state_for(touched_ms, now_ns=self.clock.now_ns)
        # The touch's own halt, as `_liquidation_check` writes it, if the crash
        # came before it.
        if not self.risk.state.halted:
            self.risk.halt("liquidation_touch")
        self.position.install_quote(state)
        outcome = self.position.emergency_reduce(FlattenCause.RISK_HALT, state)
        # P2: the flatten did not finish. Two shapes, one claim. Either the
        # touched minute cannot price what it left open -- `valuation_mark`
        # refuses its mark, the same predicate `_liquidation_check` answers
        # 6.7 with and `mark_to_market` raises `ValuationUnknown` on, so the
        # recovery may not value the held leg at that minute's close either --
        # or a leg is still held on a minute that CAN price it, and then the
        # standing rules are kept and only the claim changes. What DID execute
        # is real and is kept either way: `emergency_reduce`'s own `finally`
        # has already booked the closed leg's fees, slippage and realised PnL,
        # and the saves below make them durable rather than losing them behind
        # a `ValuationUnknown` raised out of the restart. The reason must not
        # begin "liquidation_touch" in EITHER shape: that prefix is the touch's
        # OWN halt (`_interrupted_touch`), and claiming it here would close the
        # sequence in the log and make every later start read a partial close
        # as the completed flatten -- whatever the minute's mark is worth. The
        # asymmetric close both shapes leave is disputed by the reconcile and
        # persisted by the save, so every later start stops on that finding
        # (`self_check`) before this recovery can run again -- nothing is
        # booked twice -- and a resolve that clears it re-enters a branch that
        # books nothing new.
        perp_held = self.position.leg(PERP_LEG).quantity != ZERO
        spot_held = self.position.leg(SPOT_LEG).quantity != ZERO
        # P2: ONE admission condition for every revaluation this recovery
        # performs, on the partial branches and the completed one alike. The
        # mark is admitted when no dispute stands, or when the standing
        # dispute is the asymmetric close this recovery's own flatten raised
        # -- the finding these branches are FOR, which questions neither
        # leg's fee history nor the ledger's arithmetic. Any other standing
        # dispute -- a `*_ledger_regressed`, whose reconcile just aborted
        # inside `emergency_reduce` -- refuses the MARK itself, not only the
        # Aegis update: the ledger's cash and booked position still describe
        # the pre-close world, so an equity drawn from them is a chimera, and
        # writing it into `last_equity` would displace the last reliable
        # valuation in the very file an operator reads first. Nothing is
        # marked and Aegis is told nothing; both files keep the equity they
        # already agree on, the dispute is saved with the ledger for the next
        # start to stop on, and the executed close stays in the executor's
        # own accounting, where the dispute says the authority is
        # (`resolve --ledger` refuses to choose between two fee histories).
        valuation_admitted = not (
            self.position.state is HedgeState.DISPUTED
            and not str(self.position.ledger.disputed).startswith("asymmetric_close")
        )
        unfinished_reason: str | None = None
        missing_close = state.spot_close is None or state.perp_close is None
        if missing_close or (perp_held and valuation_mark(state.mark) is None):
            # The touched minute cannot produce a carry valuation:
            # `last_equity` stays the last mark genuinely valued, Aegis is told
            # nothing newer here (its persisted equity already agrees with
            # that mark), and `_halt` journals the legs as the stores actually
            # hold them. The funding booking below MAY still move the equity:
            # a settlement row lands on a complete minute that can value the
            # position, and that minute's mark is legitimate -- the runbook's
            # rule, that the next minute able to value the position marks it
            # and its `ledger_effect` carries the new equity.
            self._save_ledger()
            self.telemetry.on_position(self.position)
            if perp_held or spot_held:
                reason = "is missing a close" if missing_close else "carries no usable mark"
                logger.warning(
                    "RECOVERED an interrupted liquidation flatten on %s only "
                    "partially: %s; the touched minute %s",
                    iso_minute(int(touched_ms) * _MS_TO_NS),
                    outcome.detail,
                    reason,
                )
                unfinished_reason = (
                    f"liquidation_unfinished: {outcome.detail}; the touched minute "
                    f"{reason}, so the ledger keeps its last valued equity"
                )
        elif perp_held or spot_held:
            # The touched minute prices what is left by the rules that always
            # priced it -- the spot at its close, the perpetual at its mark --
            # under the ONE admission condition above. The touch stays
            # unfinished either way, and the record's ``position_after``
            # states which leg.
            if not valuation_admitted:
                self._save_ledger()
                logger.warning(
                    "RECOVERED an interrupted liquidation flatten on %s only "
                    "partially: %s; a leg is still held and the ledger's own "
                    "history is disputed, so nothing is marked",
                    iso_minute(int(touched_ms) * _MS_TO_NS),
                    outcome.detail,
                )
                unfinished_reason = (
                    f"liquidation_unfinished: {outcome.detail}; a leg is still "
                    "held and the ledger's own history is disputed, so the "
                    "position is left as the stores hold it and both files "
                    "keep the last equity genuinely valued"
                )
            else:
                flattened = self.position.mark_to_market(state)
                self._save_ledger()
                if self._ledger_may_speak():
                    self.risk.update_equity(float(flattened.equity))
                logger.warning(
                    "RECOVERED an interrupted liquidation flatten on %s only "
                    "partially: %s; a leg is still held",
                    iso_minute(int(touched_ms) * _MS_TO_NS),
                    outcome.detail,
                )
                unfinished_reason = (
                    f"liquidation_unfinished: {outcome.detail}; a leg is still "
                    "held -- the record's position_after states which -- so the "
                    "flatten is not claimed complete however the minute prices it"
                )
            # Either way the hedge moved and the runner halts, with no tick to
            # refresh the gauges.
            self.telemetry.on_position(self.position)
        else:
            # The completed flatten revalues on the SAME admission condition:
            # the legs reached flat, but a ledger whose reconcile aborted on a
            # regressed fee history never booked the close they made, and
            # marking on top of it would displace the last reliable valuation
            # with a chimera of pre-close cash and a booked margin for a
            # position the stores no longer hold. The dispute is saved and the
            # next start stops on it; the legs stand as the stores hold them.
            if valuation_admitted:
                flattened = self.position.mark_to_market(state)
                self._save_ledger()
                if self._ledger_may_speak():
                    self.risk.update_equity(float(flattened.equity))
            else:
                self._save_ledger()
            self.telemetry.on_position(self.position)
            logger.warning(
                "RECOVERED an interrupted liquidation flatten on %s: %s",
                iso_minute(int(touched_ms) * _MS_TO_NS),
                outcome.detail,
            )
        # And, as every halted start does, a settlement owed across the touch
        # whose row has landed: the touch's own bound decides which rows the
        # recorded leg answers (R1-g, RR-1). BEFORE the effect below is
        # built, so the block the halt carries describes the ledger as the
        # booking saved it -- its funding and equity include the settlement --
        # and not the ledger as it stood before the booking: a record that
        # quotes less than the file holds is a booking with no evidence, and
        # `_state_ahead_of_log` reads exactly this block against the file.
        problem = self._book_owed_funding()
        # The block the runbook's no-mark flatten rule requires: the
        # reduction really paid these cumulative figures, and its equity is
        # the ledger's last genuinely valued one, never a fresh valuation. A
        # ledger that was never valued has none to repeat, and the block is
        # then left out, as it is for a ledger that may not speak.
        equity = self.position.ledger.state.last_equity
        effect = None if equity is None else self._ledger_effect_if_readable(equity)
        if unfinished_reason is not None:
            return self._halt(problem or unfinished_reason, ledger_effect=effect)
        if not valuation_admitted:
            # The legs may both have reached flat, but the ledger's reconcile
            # aborted on a dispute about its own history, so the close was
            # never booked onto it and the completion may not be claimed.
            # The halt names the dispute -- the finding an operator needs --
            # and must NOT begin ``liquidation_touch``: that prefix is the
            # touch's OWN halt, and claiming it would close the sequence in
            # the log with a claim the ledger's own dispute contradicts. The
            # next start stops on the persisted dispute (`self_check`)
            # before this recovery can run again, so nothing re-executes and
            # nothing accrues twice.
            return self._halt(
                problem or f"identity_violation: {self.position.ledger.disputed}",
                ledger_effect=effect,
            )
        return self._halt(
            problem or f"liquidation_touch: {outcome.detail} (completed after a restart)",
            ledger_effect=effect,
        )

    def _resync_exposure(self) -> None:
        """R1-i: make Aegis's per-symbol exposure the one the stores imply.

        A fill reaches Aegis (`FuturesExecutor._report_exposure` persists
        ``open_positions``) before the store that books it is saved. A process
        killed between the two leaves Aegis counting a fill the store -- the
        dry-run venue -- never booked, or, once one leg's store is saved and the
        other's is not, counting neither correctly. The crash harness found both.
        Whatever the crash, the stores are the authority for what is held, so the
        exposure Aegis holds for each leg's symbol is set to what the store
        implies (:func:`chimera.demo.inspection.store_exposure`) -- the value the
        uninterrupted run reported -- and a ``RECOVERY`` record restates the
        risk hash so the next start's continuity check reads the repaired state
        as this campaign's own. An ordinary restart finds nothing to change and
        writes nothing. Not while R1-c seals the engine: it persists nothing.
        """
        if self.risk.continuity_disputed:
            return
        implied = {
            executor_symbol: store_exposure(executor.store, executor_symbol)
            for executor, executor_symbol in (
                (self.position.spot, self.position.config.spot_symbol),
                (self.position.perp, self.position.config.perp_symbol),
            )
        }
        held = self.risk.state.open_positions
        changed: dict[str, Any] = {}
        for symbol, value in implied.items():
            if held.get(symbol) == value:
                continue
            changed[symbol] = {"aegis": held.get(symbol), "store": value}
            if value is None:
                self.risk.close_position(symbol)
            else:
                self.risk.set_position_exposure(symbol, value)
        if not changed:
            return
        logger.warning("RECOVERED Aegis exposure to the stores: %s", changed)
        self._append(
            RecordKind.RECOVERY,
            self._minute_ns(),
            {
                "recovery": {
                    "cause": RecoveryCause.EXPOSURE_RESYNC.value,
                    "detail": (
                        "Aegis's exposure for a leg did not match the store's position "
                        "(a fill's report persisted before or after the store that books "
                        "it, across a crash). The store is the authority for what is "
                        "held, so Aegis now counts what it holds"
                    ),
                    "affected_minute": iso_minute(self._minute_ns()),
                    "evidence_excluded_minute": None,
                    "exposure": changed,
                },
                # Restated, so the next start compares the repaired file with a
                # statement that describes it.
                "risk": {**_risk_statement(self.risk), "decisions": []},
                "veto_or_rejection": {
                    "stage": "recovery",
                    "label": RecoveryCause.EXPOSURE_RESYNC.value.lower(),
                    "detail": "exposure re-synchronised to the stores",
                },
            },
        )
        self.save_state()

    @property
    def emergency_trace(self) -> emergency.EmergencyTrace:
        """The emergency record as this process found it (read-only, R1-i)."""
        return self._emergency

    def _arm_emergency(self) -> None:
        """Create the reserve if there is none. Never overwrites a tripped one."""
        try:
            emergency.arm(self.state_dir)
        except OSError as exc:
            raise PersistenceFailure(emergency.EMERGENCY_NAME, "arm", errno_name(exc)) from exc

    def record_persistence_failure(
        self, failure: PersistenceFailure, *, command: str = ""
    ) -> bool:
        """Write the failure into the emergency reserve. True if it was fsynced.

        R1-i's "attempting to append the halt reason to a pre-allocated
        emergency record". Called on the way OUT of a process whose disk has
        failed -- by ``tools/demo_run.py``, which exits non-zero whatever this
        returns. It reads only what is already in memory and writes only the
        reserve; it appends nothing to the decision log and saves no state file,
        because each of those is a write the failed disk may refuse again.

        The halt reason is the failure itself, and the runner's own earlier
        halt reason, if it had one, rides beside it: a disk can fail inside the
        very `_halt` that was writing the first one down.
        """
        prior = self.halt_reason
        if not prior and self._risk is not None:
            prior = self._risk.state.halt_reason or None
        minute = self.cursor.last_minute_processed
        payload = {
            "failure": {
                "role": failure.role,
                "operation": failure.operation,
                "errno": failure.errno,
            },
            "halt_reason": f"persistence_failure: {failure.summary()}",
            "prior_halt_reason": prior or None,
            "command": command or None,
            "runner_state": self.state.value,
            "last_minute_processed": (
                None if minute is None else iso_minute(int(minute) * _MS_TO_NS)
            ),
            # Named `log_head`, not `..._hash`: the trace is copied verbatim into
            # a RECOVERY record, and the decision log holds every `*_hash` field
            # to a `sha256:` digest -- which an empty head is not.
            "log_head": self.last_record_hash or None,
            "runner_now_ns": self.clock.now_ns if self.clock.started else None,
        }
        return emergency.trip(
            self.state_dir, {key: value for key, value in payload.items() if value is not None}
        )

    def _log_records(self) -> Iterable[Mapping[str, Any]]:
        """Every readable record, oldest first. Read-only."""
        from chimera.demo.decision_log import day_files, read_records

        for path in day_files(self.state_dir / LOG_DIR_NAME):
            yield from read_records(path)

    def _write_emergency_recovery(self) -> None:
        """Copy the emergency record into the log, once per trace."""
        trace = self._emergency
        for record in self._log_records():
            recovery = record.get("recovery")
            if (
                isinstance(recovery, Mapping)
                and recovery.get("cause") == RecoveryCause.PERSISTENCE_FAILURE.value
                and recovery.get("emergency_digest") == trace.digest
            ):
                return
        self._write_recovery(
            _Recovery(
                cause=RecoveryCause.PERSISTENCE_FAILURE,
                reason=(
                    "the emergency record holds a persistence failure from an earlier "
                    f"process ({trace.summary()}). It records the failure class and the "
                    "transition it happened in; which writes reached disk before the "
                    "process stopped is not asserted. The runner halts until an operator "
                    "acknowledges it with `resolve --emergency`"
                ),
                recoverable=True,
                extra={
                    "emergency_state": trace.state.value,
                    "emergency_digest": trace.digest or None,
                    "emergency_slots": [dict(slot) for slot in trace.slots],
                    **({"emergency_detail": trace.detail} if trace.detail else {}),
                },
            )
        )

    def _incomplete_operator_requests(self) -> list[Mapping[str, Any]]:
        """The ``requested`` operator records no later record completes or reports.

        A request is completed by a record carrying its ``request_seq`` -- the
        command's own completion (an ``OPERATOR`` with ``phase: completed``, or
        a ``RESUME``) -- or already reported by an ``OPERATOR_INCOMPLETE``
        ``RECOVERY`` for the same seq, so each is reported once.
        """
        open_requests: dict[int, Mapping[str, Any]] = {}
        for record in self._log_records():
            operator = record.get("operator")
            if isinstance(operator, Mapping):
                if operator.get("phase") == "requested" and isinstance(record.get("seq"), int):
                    open_requests[int(record["seq"])] = operator
                elif isinstance(operator.get("request_seq"), int):
                    open_requests.pop(int(operator["request_seq"]), None)
            recovery = record.get("recovery")
            if (
                isinstance(recovery, Mapping)
                and recovery.get("cause") == RecoveryCause.OPERATOR_INCOMPLETE.value
                and isinstance(recovery.get("request_seq"), int)
            ):
                open_requests.pop(int(recovery["request_seq"]), None)
        return [{"seq": seq, **dict(op)} for seq, op in sorted(open_requests.items())]

    def _write_incomplete_operator_recovery(self) -> None:
        for request in self._incomplete_operator_requests():
            command = str(request.get("command", "?"))
            self._write_recovery(
                _Recovery(
                    cause=RecoveryCause.OPERATOR_INCOMPLETE,
                    reason=(
                        f"the operator `{command}` requested at seq {request['seq']} has "
                        "no completion record: the process stopped between the request "
                        "and its completion. Which of its writes reached disk is not "
                        "asserted; this start judges the state files as it finds them, "
                        "and the command may be run again"
                    ),
                    recoverable=True,
                    extra={"request_seq": int(request["seq"]), "command": command},
                )
            )

    def _operator_requested(
        self, command: str, note: str, details: Mapping[str, Any] | None = None
    ) -> int:
        """R1-i: append the operator's ``requested`` record BEFORE any mutation.

        Every operator mutation is attributable before it happens: a process
        killed between this record and the completion leaves a log that names
        the command, the operator's note and what it was going to do, and the
        next start reports the unfinished request (`OPERATOR_INCOMPLETE`)
        instead of leaving a state change nobody wrote down. Returns the
        record's ``seq``, which the completion record cites.
        """
        seq = self.log.next_seq
        self._append(
            RecordKind.OPERATOR,
            self._minute_ns(),
            {
                "operator": {
                    "command": command,
                    "note": note,
                    "phase": "requested",
                    **dict(details or {}),
                }
            },
        )
        return seq

    def standing_disputes(self) -> list[tuple[str, str]]:
        """Every dispute this runner holds now, as ``(resolve selector, what)``.

        R1-i: one clearing path per dispute kind, named. `resume` refuses while
        any of these stands, and says which `resolve` clears it.
        """
        found: list[tuple[str, str]] = []
        # First: a recorded persistence failure is what the start halted on, and
        # it is acknowledged before anything the failed writes left is judged.
        if self._emergency.needs_attention:
            found.append(("--emergency", self._emergency.summary()))
        if self._risk is None or self._position is None:
            return found
        legs = (
            (SPOT_LEG, self.position.spot, self.position.config.spot_symbol),
            (PERP_LEG, self.position.perp, self.position.config.perp_symbol),
        )
        for _leg, executor, symbol in legs:
            detail = executor.store.state.disputed.get(symbol)
            if detail:
                found.append((f"--symbol {symbol}", f"{symbol}: {detail}"))
        for symbol, detail in sorted(self.risk.state.reconciliation_disputed.items()):
            selector = f"--symbol {symbol}"
            if not any(item[0] == selector for item in found):
                found.append((selector, f"{symbol}: {detail}"))
        ledger = self.position.ledger.disputed
        if ledger is not None:
            kind = ledger_dispute_kind(ledger)
            if kind.endswith("_reconciliation_mismatch"):
                symbol = dict((leg, sym) for leg, _e, sym in legs).get(
                    kind.split("_", 1)[0], ""
                )
                selector = f"--symbol {symbol}"
                if not any(item[0] == selector for item in found):
                    found.append((selector, ledger))
            else:
                found.append((f"--ledger {kind}", ledger))
        if self.risk.continuity_disputed:
            found.append(("--risk-state", self.risk.state.halt_reason))
        if self.risk.state.halted and is_equity_reconciliation_halt(
            self.risk.state.halt_reason
        ):
            found.append(("--equity", self.risk.state.halt_reason))
        return found

    @property
    def risk_continuity(self) -> RiskContinuity:
        """R1-c's load-time verdict. Fixed for this runner's life, like the read.

        Available WITHOUT `start()`, because the command that tells an operator
        what is wrong must not be one that first has to run: the CLI's `status`
        reports it from here, exactly as it reports the ledger complaint.
        """
        return self._risk_continuity

    def _state_ahead_of_log(self) -> str:
        """What the persisted state holds that the log's last record does not.

        Section 9.3's own crash window, and the only one that leaves both files
        internally consistent: each verifies, each is complete, and the two
        disagree about what happened. Returns a description, or an empty string
        when they agree.

        Two things are compared, because a position change is not the only thing
        a lost record can hide. The **legs** catch a fill that was persisted and
        never recorded; the **ledger** catches a funding settlement or a set of
        frictions that was booked and never recorded -- which moves no quantity
        at all, and which the leg comparison alone therefore cannot see.

        Both sides are read from files that are already loaded: the active
        executors' stores when startup has built them, otherwise the dedicated
        read-only inspection snapshot, plus the carry ledger. The derived hedge
        state is deliberately not consulted -- it reads FLAT until
        ``reconstruct()`` runs whatever the stores hold.
        """
        last_position = self._last_block("position_after")
        legs = (
            self._position_block()
            if self._position is not None
            else self._inspection.position_block()
        )
        if last_position is None:
            if legs["spot_qty"] != "0" or legs["perp_qty"] != "0":
                return (
                    f"the stores hold {legs['spot_qty']} spot and {legs['perp_qty']} perp "
                    "and no record in the log describes a position."
                )
        else:
            for field_name in ("spot_qty", "perp_qty"):
                if str(last_position.get(field_name)) != legs[field_name]:
                    return (
                        f"the stores hold {field_name}={legs[field_name]} and the log's "
                        f"last position record says {last_position.get(field_name)}."
                    )

        last_ledger = self._last_block("ledger_effect")
        if (
            last_ledger is not None
            and self._ledger_for_read().outcome is not LoadOutcome.UNREADABLE
        ):
            # An UNREADABLE ledger is a placeholder holding nothing, so every
            # field disagrees with the log and the comparison would manufacture
            # a LOG_BEHIND_STATE out of a file it could not read. `self_check`
            # halts on the dispute before RECOVER runs, so this is defence in
            # depth rather than a live path -- but the guard is what makes that
            # true by design instead of by ordering.
            ledger = self._ledger_for_read().state
            booked = {
                "funding": str(ledger.net_funding),
                "fees": str(ledger.fees),
                "slippage": str(ledger.slippage),
                "realised": str(ledger.realised),
            }
            for field_name, value in booked.items():
                if str(last_ledger.get(field_name)) != value:
                    return (
                        f"the carry ledger holds {field_name}={value} and the log's last "
                        f"ledger record says {last_ledger.get(field_name)}."
                    )
        return ""

    def _last_block(self, name: str) -> Mapping[str, Any] | None:
        """The newest ``name`` block in the log, or None if no record carries one."""
        from chimera.demo.decision_log import day_files, read_records

        for path in reversed(day_files(self.state_dir / LOG_DIR_NAME)):
            found: Mapping[str, Any] | None = None
            for record in read_records(path):
                block = record.get(name)
                if isinstance(block, Mapping):
                    found = block
            if found is not None:
                return found
        return None

    # ------------------------------------------------------------------
    # the tick loop
    # ------------------------------------------------------------------
    def tick(self, minute_ms: int) -> TickOutcome:
        """One minute, through section 8.1's tick loop."""
        self._require_active("tick")
        if self.state is RunnerState.FEED_STALLED:
            # R1-f: nothing is decided while the feed is stale. Only the gate
            # (`check_feed`) leaves this state, and only on a fresh minute.
            raise RunnerError(
                "tick refused: the runner is FEED_STALLED, and no minute is decided "
                "until the READY gate has seen a fresh one"
            )
        # R1-g: a minute that cannot be decided yet is left exactly as it was
        # found -- checked before the clock observes its close, before any state
        # is entered and before anything is counted -- so the retry is simply
        # the first attempt, whenever it comes. Only "not yet" waits. Anything
        # else the gate raises -- a day that stays unreadable, a malformed
        # settlements file, a defect -- halts here, exactly as `state_for`'s
        # does below: swallowing it would decide the minute with its funding
        # gate silently off, and `state_for` reads neither the day before nor
        # the announcements the gate reads, so it would not catch it again
        # (independent review of PR #108, finding F5).
        try:
            pending = self.cursor.funding_pending(minute_ms)
        except FeedNotReady as exc:
            return self._deferred(minute_ms, str(exc))
        except Exception as exc:
            reason = f"feed_unreadable: {exc}"
            self._halt(reason)
            return TickOutcome(minute_ms, self.state, RecordKind.HALT, detail=reason)
        self.telemetry.on_funding_deferral(instant_ms=pending)
        if pending is not None:
            # Before the safety pass, which may flatten: the leg and the window
            # it would zero are what the settlement is owed on (PR #108, N2).
            # The one write a deferral makes, and it is not the minute's: once
            # per instant, so a repeated pass writes nothing, and the entry
            # leaves the ledger in the save that books the row.
            if self.position.note_funding_owed(int(pending) * _MS_TO_NS):
                self._save_ledger()
            stopped = self._deferral_safety(minute_ms, pending)
            if stopped is not None:
                return stopped
            return self._deferred(
                minute_ms,
                f"the funding instant {pending} (epoch ms) is scheduled at or before "
                "this minute's close and the recorder has not recorded its settlement "
                "row yet",
            )
        minute_ns = int(minute_ms) * _MS_TO_NS
        self.clock.observe(minute_ns + MINUTE_NS)

        self._enter(RunnerState.DATA_READY)
        try:
            state = self.cursor.state_for(minute_ms, now_ns=self.clock.now_ns)
        except FeedNotReady as exc:
            # A day rewritten between the check above and this read. The clock
            # has observed this minute's close, and that is not unwound: it is
            # a maximum, the retry observes the same instant, and the minute is
            # the next one decided, so no later instant moves. Unwinding would
            # make it non-monotone, which every staleness veto rests on.
            self._enter(RunnerState.READY)
            return self._deferred(minute_ms, str(exc))
        except Exception as exc:
            # A feed the runner cannot read is a halt, never a traceback out of
            # the tick loop. `state_for` reads the funding settlements too (for
            # the minute's `funding_last` input), so an unreadable settlements
            # row reaches this line before `_settle_funding` ever runs -- and a
            # process that died here would leave no HALT record, no reason and no
            # saved state, which is the one outcome section 8.1 has no row for.
            reason = f"feed_unreadable: {exc}"
            self._halt(reason)
            return TickOutcome(minute_ms, self.state, RecordKind.HALT, detail=reason)
        # No `risk.note_feed` here any more (R1-f). It compared this minute's
        # close with a clock `observe` had just set to that same close, so the
        # delay was zero by construction and the mark could never be set.
        # Staleness is the READY gate's (`check_feed`), on the operational
        # clock, before any minute is taken on.
        #
        # Counted here, before anything is decided about the minute, because the
        # quantity is "minutes attempted": a minute that halts inside a rule is
        # still one the runner took on, and a counter that skipped it would read
        # healthiest exactly when the campaign was failing. Nothing in this call
        # is decision-derived, and nothing reads it back.
        self.telemetry.on_minute(minute_ns=minute_ns, missing=state.missing)

        # The minute's book, on the model both legs fill against, and the model's
        # clock moved whether or not one arrived. Before the incomplete branch,
        # because a minute with no book still has to age the previous one.
        self.position.install_quote(state)

        if not state.complete:
            return self._incomplete(minute_ms, state)

        stopped = self._safety_checks(minute_ms, state)
        if stopped is not None:
            return stopped

        self._enter(RunnerState.RULE_EVALUATION)
        portfolio = self._portfolio(state)
        decisions: list[RuleDecision] = []
        for rule in self.rules:
            try:
                decision = rule.evaluate(state, portfolio)
                # Defence in depth. `RuleDecision.is_actionable` is decided by
                # the TYPE of the target, which is the guarantee that matters:
                # a shadow rule returns `SignalOnly` and `HedgedPosition.plan`
                # cannot accept one. This cross-check catches the other
                # direction -- a rule that DECLARES itself signal-only and then
                # returns a `HedgeTarget` -- which the type alone cannot, and
                # which would be a shadow rule quietly acquiring the ability to
                # trade.
                if decision.is_actionable and not getattr(rule, "actionable", False):
                    raise RuleError(
                        f"{rule.rule_id} declares actionable=False but returned a "
                        "HedgeTarget. A signal-only rule may never size a position"
                    )
                decisions.append(decision)
            except RuleError as exc:
                self._halt(f"rule_exception: {rule.rule_id}: {exc}")
                return TickOutcome(
                    minute_ms, self.state, RecordKind.HALT, detail=f"rule_exception: {exc}"
                )
            except Exception as exc:  # a rule may raise anything; none of it decides
                self._halt(f"rule_exception: {rule.rule_id}: {exc!r}")
                return TickOutcome(
                    minute_ms, self.state, RecordKind.HALT, detail=f"rule_exception: {exc!r}"
                )

        return self._decide(minute_ms, state, decisions, portfolio)

    def _safety_checks(
        self, minute_ms: int, state: MarketState, *, stalled: bool = False
    ) -> TickOutcome | None:
        """The part of a tick that keeps a held position safe. Returns an outcome
        when it stopped the minute.

        Shared by `tick` and R1-f's `stall_tick`, so the checks a stall keeps
        running are the tick's own and cannot drift from them.
        """
        if self.risk.check_kill_switch():
            self._halt("kill_switch")
            return TickOutcome(minute_ms, self.state, RecordKind.HALT, detail="kill_switch")

        # Section 6.5's funding, before anything decides. A settlement is a cash
        # flow that has ALREADY happened by this minute's close, so booking it
        # first is what makes the equity the rule is sized against, the equity
        # Aegis judges, and the equity section 6.7's liquidation check reads all
        # describe the same instant. Booking it after the decision would have the
        # minute decided on money the position no longer had.
        problem = self._settle_funding(minute_ms, state, stalled=stalled)
        if problem is not None:
            self._halt(problem)
            return TickOutcome(minute_ms, self.state, RecordKind.HALT, detail=problem)

        # The hand-over, on a tick (a stall tick decides nothing, so it hands
        # nothing over). What was owed while the minute waited stays only if a
        # flatten since took that exposure away; on the leg still held, the
        # ordinary path books the row in its own window, as it did before
        # anything was owed (PR #108, N2R-1). Not before the switch and this
        # minute's booking: a halt there leaves no ordinary path to answer the
        # row, and the entry is then the only record of it (RR-2). From here on
        # every halt is one a replay of the same files meets in the same minute
        # -- a touch below included, and a touch here ends the exposure at this
        # minute's close, before any later row. Before the touch's mark, so the
        # save persists no equity Aegis has not been told (R1-b); a crash before
        # the decision re-ticks this minute, and nothing is owed any more.
        if not stalled and self.position.release_funding_owed():
            self._save_ledger()

        # Section 6.7, per minute while HEDGED or PARTIAL, and before the rule
        # for the same reason: a touched position is flattened and halted, and a
        # rule that had already sized an increase against it would be sizing
        # against a position that no longer exists.
        return self._liquidation_check(minute_ms, state)

    def _decide(
        self,
        minute_ms: int,
        state: MarketState,
        decisions: Sequence[RuleDecision],
        portfolio: Mapping[str, Any],
    ) -> TickOutcome:
        minute_ns = int(minute_ms) * _MS_TO_NS
        actionable = [d for d in decisions if d.is_actionable]
        if len(actionable) > 1:
            self._halt(
                "more than one rule produced an actionable target: "
                f"{[d.rule_id for d in actionable]}. A campaign runs exactly one"
            )
            return TickOutcome(
                minute_ms, self.state, RecordKind.HALT, decisions=list(decisions)
            )

        self._enter(RunnerState.RISK_CHECK)
        intents: list[Any] = []
        veto: dict[str, Any] | None = None
        # R1-i: section 6.3's correction, wired. A PARTIAL position is not
        # re-planned from the rule's target every minute with no end: while the
        # rule still wants a position, the minute is a CORRECTION step -- retry
        # within the persisted window, then flatten -- and only a rule that
        # wants nothing closes it the ordinary way. Also when no rule is
        # actionable this minute: a one-legged position is corrected regardless.
        correcting = self.position.state is HedgeState.PARTIAL and not (
            actionable and actionable[0].target.quantity == ZERO
        )
        # R1-i: a minute acts once. A re-tick of a minute whose correction
        # flatten already reached the stores (a crash before its DECISION) finds
        # the position flat, and without this the rule would open a new one in
        # the same minute -- an action the uninterrupted run never took, which
        # opens one minute later. The stores' own flatten record, stamped by the
        # decision clock at this minute's close, is the evidence.
        already_corrected = self._corrected_this_minute(minute_ns)
        if already_corrected:
            correcting = False
        if actionable and not correcting and not already_corrected:
            target = actionable[0].target
            assert isinstance(target, HedgeTarget)
            target = self._target_to_act_on(target)
            intents = self.position.plan(target, state)
            if not intents and target.quantity != self.position.leg("spot").quantity:
                veto = {
                    "stage": "risk",
                    "label": "no_intent",
                    "detail": (
                        "the position planned nothing for a target that differs from the "
                        "held quantity: Aegis, a halt, or an incomplete minute refused it"
                    ),
                }

        executed = False
        outcome = None
        orders_before = _order_ids(self.position)
        if correcting or (intents and veto is None):
            self._enter(RunnerState.EXECUTION)
            try:
                if correcting:
                    outcome = self.position.correct(
                        state,
                        equity=float(portfolio["equity"]),
                        now_ns=minute_ns + MINUTE_NS,
                    )
                    intents = list(outcome.intents)
                else:
                    outcome = self.position.apply(
                        intents, state, equity=float(portfolio["equity"])
                    )
                executed = True
            except ReconciliationRequired as exc:
                # Persisted BEFORE the halt, and that order is the whole point.
                # `HedgedPosition.apply` books this cycle into the ledger from a
                # `finally` (`hedge.py`), so by the time this handler runs the
                # in-memory ledger already holds the fills' fees, slippage,
                # realised PnL and the new principal and margin -- and the only
                # `save` on this path is the one below the halt, which the
                # `return` skips. Until this line the durable write happened in
                # `shutdown()`, so a process killed at the halt boundary lost the
                # booking: `reconstruct` re-derives fees and realised PnL from
                # the executors' accumulators on the next start, but no executor
                # accumulates SLIPPAGE, so that cycle's slippage was gone for
                # good and the restart reported the wrong dispute cause.
                # Correctness must not depend on a clean shutdown.
                self._save_ledger()
                self._halt(f"dispute: {exc}")
                return TickOutcome(
                    minute_ms, self.state, RecordKind.HALT, decisions=list(decisions)
                )
            except Exception as exc:
                # Every other stage of the tick loop guarantees a HALT record by
                # catching `Exception`; this one did not, and it is the stage
                # that books. `_reconcile_ledger` runs from `apply`'s `finally`,
                # so a `NotBootstrapped` or `FuturesError` from the SECOND leg's
                # `require_ready`, a `LedgerError` from `book_position`, or a
                # venue error escaped `tick()` with the first leg filled and
                # booked, no HALT record, and a traceback out of the CLI -- the
                # same loss the `ReconciliationRequired` branch above exists to
                # prevent, reached by a different exception type.
                self._save_ledger()
                reason = f"execution_error: {exc}"
                self._halt(reason)
                return TickOutcome(
                    minute_ms, self.state, RecordKind.HALT, decisions=list(decisions)
                )

            self._enter(RunnerState.RECONCILIATION)
            if outcome.state is HedgeState.DISPUTED:
                # The same window, reached without a raise: `_reconcile_ledger`
                # booked the cycle and then disputed (an asymmetric close, or a
                # leg whose executor ledger regressed).
                self._save_ledger()
                self._halt(f"dispute: {outcome.detail}")
                return TickOutcome(
                    minute_ms, self.state, RecordKind.HALT, decisions=list(decisions)
                )

        # Section 8.1's RECONCILIATION row: "every 60 minutes and after any
        # execution". Both arms land here, and a veto reaches neither -- a minute
        # that changed nothing has nothing new to compare, and the periodic arm
        # is what covers the long stretches of holding.
        if executed or self._reconcile_due(minute_ms):
            self._enter(RunnerState.RECONCILIATION)
            reason = self._reconcile(minute_ms, state, after_execution=executed)
            if reason is not None:
                # `_reconcile` has TWO exits, and only the far one saves. Its
                # `reconciliation_error` branch returns from ABOVE its own
                # `_save_ledger` -- a venue error, or an OSError persisting a
                # store on the mismatch branch, which is the runbook's disk-low
                # case -- and by then `apply` has already booked this cycle.
                # Saving here covers both exits, so no reason `_reconcile` can
                # return leaves the booking in memory only.
                self._save_ledger()
                self._halt(reason)
                return TickOutcome(
                    minute_ms, self.state, RecordKind.HALT, decisions=list(decisions)
                )

        # Section 8.1's RISK_CHECK exit: a veto skips EXECUTION and
        # RECONCILIATION and continues FORWARD to PERSISTENCE.
        self._enter(RunnerState.PERSISTENCE)
        mark = self.position.mark_to_market(state)
        if self.position.state is HedgeState.DISPUTED:
            # `mark_to_market` is itself a mutation -- `CarryLedger.mark` moves
            # `last_equity` and `worst_equity`, and `check_identity` is what set
            # the dispute -- so this branch has the same shape as the two above:
            # booked in memory, and the save is below the `return`.
            self._save_ledger()
            self._halt("identity_violation")
            return TickOutcome(
                minute_ms, self.state, RecordKind.HALT, decisions=list(decisions)
            )
        # Through the same helper as the halt paths above, so the runner has one
        # ledger-persist call and not two spellings of it three lines apart.
        self._save_ledger()
        self.risk.update_equity(float(mark.equity), now=_equity_mark_time(self.clock.now_ns))
        self.cursor.mark_processed(minute_ms)

        record_hash = self._append(
            RecordKind.DECISION,
            minute_ns,
            self._decision_payload(
                state, decisions, intents, veto, outcome, mark, orders_before
            ),
        )
        self.save_state()

        self._enter(RunnerState.REPORTING)
        # Section 8.1's REPORTING state, and the only place a decision-derived
        # number reaches Prometheus. It runs after the DECISION record and the
        # runner state file are both on disk, so every series it moves describes
        # a minute that is already evidence; the emitter returns nothing and the
        # tick's outcome below does not mention it.
        self.telemetry.on_reporting(
            position=self.position,
            risk=self.risk,
            mark=mark,
            market=state,
            decisions=decisions,
            veto=veto,
        )
        self._enter(RunnerState.READY)
        return TickOutcome(
            minute_ms,
            self.state,
            RecordKind.DECISION,
            decisions=list(decisions),
            vetoed=veto is not None,
            executed=executed,
            record_hash=record_hash,
        )

    # ------------------------------------------------------------------
    # reconciliation (section 8.1)
    # ------------------------------------------------------------------
    def _reconcile_due(self, minute_ms: int) -> bool:
        """Whether this minute is one of section 8.1's hourly ones.

        A pure function of the processed minute and the persisted anchor, with no
        clock and no counter of ticks. That is what makes it survive both a
        replay and a restart: the replay walks the same minutes and reconciles at
        the same ones, and a process that restarts every fifty-nine minutes still
        meets the sixtieth, because the anchor is the last minute a
        reconciliation was PERFORMED FOR and not the last time this process
        started.

        With no anchor -- a fresh campaign, or a version 1 state file -- the
        answer is yes. A campaign reconciles the first complete minute it sees.
        """
        every = int(self.config.runner_setting("reconcile_every_minutes"))
        if every <= 0:
            return False
        if self.last_reconcile_minute_ms is None:
            return True
        return int(minute_ms) - self.last_reconcile_minute_ms >= every * 60_000

    def _reconcile(
        self, minute_ms: int, state: MarketState, *, after_execution: bool
    ) -> str | None:
        """Compare both legs against the venue's view. Returns a halt reason.

        The comparison itself is :meth:`FuturesExecutor.reconcile`, unchanged and
        not reimplemented: it is already the fail-closed one. A mismatch there
        marks the symbol disputed in the store, moves every open order on it to
        ``RECONCILIATION_REQUIRED`` -- which ``require_ready`` then refuses to
        plan through -- and raises ``chimera_futures_reconciliation_total``. What
        this method adds is the three things the plan asks of the runner and the
        executor cannot do for itself: tell Aegis (section 7.3's
        ``note_reconciliation``, which vetoes increases on the disputed symbol
        and SURVIVES a restart, cleared only by an operator note), write the
        evidence, and halt.

        The record is written on agreement too. A reconciliation that ran and
        agreed is the evidence that the check is alive; a log that only ever held
        mismatches could not tell "reconciled hourly, always agreed" from "never
        reconciled", which is exactly the state this build was in before PR-10R.
        """
        minute_ns = int(minute_ms) * _MS_TO_NS
        legs = (
            (SPOT_LEG, self.position.spot, self.position.config.spot_symbol, state.spot_close),
            (PERP_LEG, self.position.perp, self.position.config.perp_symbol, state.mark),
        )
        results: list[dict[str, Any]] = []
        mismatched: list[str] = []
        for leg, executor, symbol, reference in legs:
            try:
                report = executor.reconcile(symbol, mark_price=reference)
            except Exception as exc:
                return f"reconciliation_error: {leg} {symbol}: {exc}"
            agreed = report.outcome is ReconciliationOutcome.AGREED
            if not agreed:
                # Only ever OPENED here. `note_reconciliation(symbol, None)` is
                # the operator's clear (section 7.2: "cleared only by operator
                # note"), and calling it on an agreement would let two states
                # that came back into agreement for an unexplained reason -- a
                # later fill happening to land on the disputed quantity -- erase
                # the dispute by themselves. `FuturesExecutor.reconcile` refuses
                # exactly that for the store's copy; Aegis's copy is held to the
                # same rule.
                self.risk.note_reconciliation(symbol, report.detail)
            results.append(
                {
                    "leg": leg,
                    "symbol": symbol,
                    "outcome": report.outcome.value,
                    "local_side": report.local.side.value,
                    "local_qty": str(report.local.quantity),
                    "reported_side": report.reported.side.value,
                    "reported_qty": str(report.reported.quantity),
                    "detail": report.detail,
                }
            )
            if not agreed:
                mismatched.append(f"{leg}:{symbol}")

        self.last_reconcile_minute_ms = int(minute_ms)
        detail = "agreed" if not mismatched else f"mismatch on {', '.join(sorted(mismatched))}"
        # Through the helper, so the runner spells "persist the ledger" one way.
        # A consistency edit and nothing more: the only difference from
        # `ledger.save()` is that a ledger which may not speak is skipped
        # rather than raising. No path reachable through `tools/demo_run.py` gets
        # here muted, in either case: `start()` halts in SELF_CHECK, `catch_up`
        # and `run_minutes` stop on HALT, and `resume` now refuses. Only a direct
        # `tick()` on an already-halted runner arrives. Skipping is still what
        # that wants -- the RECONCILIATION record is written and the stale file
        # is left exactly as it was found.
        self._save_ledger()
        self._append(
            RecordKind.RECONCILIATION,
            minute_ns,
            {
                "inputs": {
                    "contract_hash": _prefixed(getattr(self.contract, "contract_hash", "")),
                    "um_minute_digest": state.perp_digest,
                    "spot_minute_digest": state.spot_digest,
                    "inputs_hash": _inputs_hash(state),
                },
                "reconciliation": {
                    "trigger": "after_execution" if after_execution else "periodic",
                    "every_minutes": int(
                        self.config.runner_setting("reconcile_every_minutes")
                    ),
                    "legs": results,
                    "outcome": (
                        ReconciliationOutcome.AGREED.value
                        if not mismatched
                        else ReconciliationOutcome.MISMATCH.value
                    ),
                },
                "risk": {**_risk_statement(self.risk), "decisions": []},
                "position_after": self._position_block(),
                "veto_or_rejection": (
                    None
                    if not mismatched
                    else {
                        "stage": "reconciliation",
                        "label": "reconciliation_mismatch",
                        "detail": detail,
                    }
                ),
            },
        )
        self.save_state()
        if mismatched:
            # Section 8.1: "mismatch -> HALT". The dispute is already recorded in
            # both the store and Aegis, and neither is cleared by anything but an
            # operator note, so a restart cannot walk away from it.
            return f"dispute: reconciliation_mismatch: {detail}"
        return None

    # ------------------------------------------------------------------
    # funding (section 6.5)
    # ------------------------------------------------------------------
    def _settle_funding(
        self, minute_ms: int, state: MarketState, *, stalled: bool = False
    ) -> str | None:
        """Book every recorded settlement this minute closed over. Returns a halt reason.

        The window is section 6.9's, and :meth:`HedgedPosition.settle_funding` is
        its authority: ``open_instant < settlement <= now``, with ``now`` the
        minute's close. Nothing here computes a funding number -- the rate, the
        mark and the notional all come from the recorded row and the position,
        and this method only decides WHICH settlements are in scope and writes
        down what was booked.

        **Exactly once**, across every path a settlement can be met twice:

        * two ticks -- the second sees the instant in ``CarryLedgerState.settled``
          and does not call the primitive at all, so no second record is written;
        * catch-up -- the same, because the window is anchored to the position's
          open instant and not to the previous tick;
        * a restart -- ``settled`` and the executor's ``applied_funding`` are both
          persisted before the next process starts;
        * a replay -- it reads the same rows in the same order from an empty
          state directory and books the same set;
        * a duplicated row in the settlements file -- the first copy books it and
          the second is skipped by the same membership test, so the log holds one
          effective record per settlement instant, which is what
          ``reports.FUNDING_SOURCE``'s per-record differencing requires.

        A settlement in scope that cannot be read -- no mark price, a rate that
        fails the plausibility refusal, another instrument's symbol -- halts the
        campaign. It is not skipped: skipping would leave the perpetual leg
        holding a position whose funding this build knows it did not book, with
        nothing in the log saying so.
        """
        ledger = self.position.ledger
        flat = (
            self.position.leg(PERP_LEG).quantity == ZERO
            and self.position.leg(SPOT_LEG).quantity == ZERO
        )
        if flat and not ledger.state.funding_owed:
            return None  # flat: section 6.5 charges the perpetual leg, and it holds nothing

        open_instant = ledger.state.open_instant_ns
        if open_instant is None and not flat:
            return (
                "funding_window_unknown: this position is not flat and the ledger records "
                "no open instant, so section 6.9's window `open_instant < settlement <= "
                "now` cannot be formed. A ledger written before the instant was recorded "
                "is refused rather than given a guessed lower bound"
            )

        minute_ns = int(minute_ms) * _MS_TO_NS
        now_ns = minute_ns + MINUTE_NS
        venue_symbol = _venue_symbol(self.contract)
        try:
            rows = list(self.cursor.settlements())
        except Exception as exc:
            return f"funding_source_unreadable: {exc}"

        for row in rows:
            try:
                instant_ns = int(row[_SETTLEMENT_FIELD]) * _MS_TO_NS
            except (KeyError, TypeError, ValueError) as exc:
                return f"funding_source_unreadable: {exc}"
            # An owed leg a touch took before this row's stamp answers nothing:
            # the entry is resolved here, unbooked (RR-1).
            if self.position.drop_funding_owed_after_exposure(instant_ns):
                self._save_ledger()
            # The leg held now, or -- for an instant recorded as owed while its
            # row was late -- the leg held across it, which a safety flatten
            # since may have zeroed (PR #108, N2).
            opened, exposure = self.position.funding_exposure(instant_ns)
            if opened is None or not (opened < instant_ns <= now_ns):
                continue
            if instant_ns in ledger.state.settled:
                continue  # already booked: no economics, and no second record
            # P1 #2: one settlement's evidence slot at a time. A slot left
            # standing by a process that died between its booking's save and
            # its record's append is the only durable statement of what that
            # settlement was booked on; booking ANOTHER settlement under it
            # would overwrite the one fact the recovery has, so it is refused
            # until the recovery start has re-evidenced the standing one. A
            # slot for THIS instant is the re-entry a pre-booking death takes,
            # and is written over with the same values.
            pending = ledger.state.funding_evidence
            if pending is not None and pending["instant_ns"] != instant_ns:
                return (
                    "funding_evidence_unresolved: the ledger holds evidence for the "
                    f"settlement at {pending['instant_ns']} whose FUNDING record the "
                    "log does not hold; that recovery runs before another settlement "
                    "may be booked"
                )
            # The halted start's entry guard, BEFORE anything is booked
            # (`stalled`: this booking is the only witness a funding row will
            # ever get -- the runner never ticks again). One standing dispute
            # may be talked over: the asymmetric close the recovery's own
            # flatten just raised, which is persisted with the ledger's save
            # and reported by the next start (`self_check`) while the booking
            # is real money the journal must show and Aegis must count. Every
            # OTHER standing dispute refuses HERE, before the accrual: a
            # `*_ledger_regressed` says the ledger's own fee history disagrees
            # with the store's, and an identity failure says its arithmetic
            # cannot be trusted -- a funding record from either would assert
            # economics no sound ledger holds. The guard blocks the ACCRUAL
            # only: the sweep's own RR-1 cleanup above may already have
            # resolved an owed entry whose recorded exposure ended before the
            # row's stamp, unbooked, exactly as it would without the guard.
            # A dispute the booking's own mark DISCOVERS is refused later, on
            # the check's actual result, with the conservative order section
            # 9.3 hoisted (booked and saved before the reason returns).
            if (
                stalled
                and self.position.state is HedgeState.DISPUTED
                and not str(self.position.ledger.disputed).startswith("asymmetric_close")
            ):
                return f"identity_violation: {self.position.ledger.disputed}"
            try:
                settlement = settlement_from_row(
                    row,
                    position_symbol=self.position.config.perp_symbol,
                    venue_symbol=venue_symbol,
                )
            except Exception as exc:
                return f"funding_unbookable: {exc}"

            if exposure.side in (PositionSide.LONG, PositionSide.SHORT):
                # R1-i: Aegis's funding guard as it stands BEFORE this
                # settlement is noted, on disk before the executor books it.
                # From the executor's save to the ledger's below, the booking is
                # torn; this record is what lets `resolve --ledger
                # funding_booking_torn` tell a settlement Aegis counted from one
                # it missed, whatever the log last restated (a RESUME, an
                # OPERATOR or an incomplete minute restates nothing).
                # P1 #2: the same save carries the settlement's full evidence
                # slot, because the booking's own save below clears the guard
                # and drops the owed entry -- and between that save and the
                # record's append a process death leaves the settlement booked
                # with its rate, mark, notional and side nowhere else on disk.
                # The slot survives the booking and is cleared only once the
                # record is verifiably in the log.
                ledger.note_funding_evidence(
                    {
                        "instant_ns": int(instant_ns),
                        "settlement_id": str(settlement.settlement_id),
                        "symbol": str(settlement.symbol),
                        "rate": str(settlement.rate),
                        "mark_price": str(settlement.mark_price),
                        "quantity": str(exposure.quantity),
                        "side": exposure.side.value,
                        "open_instant_ns": int(opened),
                        "booked_minute_ms": int(minute_ms),
                        "um_minute_digest": str(state.perp_digest),
                        "spot_minute_digest": str(state.spot_digest),
                        "inputs_hash": _prefixed(_inputs_hash(state)),
                        "funding_adverse_streak": int(self.risk.state.funding_adverse_streak),
                        "funding_halt": bool(self.risk.state.funding_halt),
                    }
                )
                ledger.note_aegis_funding_before(
                    instant_ns,
                    funding_adverse_streak=self.risk.state.funding_adverse_streak,
                    funding_halt=self.risk.state.funding_halt,
                )
                self._save_ledger()
            try:
                flow = self.position.settle_funding(
                    settlement, open_instant_ns=opened, now_ns=now_ns
                )
            except Exception as exc:
                return f"funding_unbookable: {exc}"
            if instant_ns not in ledger.state.settled:
                # The primitive declined it. It agrees with the window this
                # method just applied, so a disagreement is a defect in one of
                # them and is refused rather than logged as a settlement.
                return (
                    f"funding_not_booked: settlement {settlement.settlement_id} fell in "
                    "this minute's window and the position did not book it"
                )

            # Aegis first, because the streak it keeps is what vetoes the next
            # increase, and the record written below carries the risk state hash.
            if exposure.side in (PositionSide.LONG, PositionSide.SHORT):
                self.risk.note_funding_settlement(
                    self.position.config.perp_symbol, exposure.side, float(settlement.rate)
                )

            mark = self.position.mark_to_market(state)
            self._note_funding_risk_mark(instant_ns)
            # Section 9.3's order: state files, then the record, then the head.
            # HOISTED above the dispute check: `settle_funding` has already
            # booked the flow and `mark_to_market` has already moved the equity
            # marks, so returning a halt reason from below an unsaved ledger left
            # the same crash window as the execution branches -- the booking in
            # memory, the disk still holding the pre-settlement ledger, and only
            # `shutdown()` to close the gap. The dispute the check is about is
            # itself ledger state (`check_identity` sets it), so persisting
            # first is what makes the next start fail closed on it.
            self._save_ledger()
            # A tick's refusal is whole: a disputed position books nothing from
            # its own minute, and the entry stays on disk as the record of what
            # the settlement is owed on (RR-4). A halted start's standing
            # disputes were settled by the entry guard before anything was
            # booked -- the asymmetric close the recovery's own flatten raised
            # is the one dispute that may be talked over -- so what remains
            # here is the tick's refusal and a refusal the mark above DISCOVERED
            # with no dispute standing: that one sets its own text (the first
            # reason, which the ledger keeps) and the clause below refuses it,
            # with the conservative order section 9.3 hoisted (booked and saved
            # before the reason returns). A refusal discovered UNDER a standing
            # dispute would change no text -- `CarryLedger.dispute` keeps the
            # first reason -- and none is reachable in this recovery: the
            # reconcile's own `book_position` has just re-stated every field
            # the identity reads from the stores, so the mark the booking
            # takes is of a freshly consistent ledger.
            if self.position.state is HedgeState.DISPUTED and (
                not stalled
                or not str(self.position.ledger.disputed).startswith("asymmetric_close")
            ):
                return f"identity_violation: {self.position.ledger.disputed}"
            if stalled and self._ledger_may_speak():
                # R1-f's stall tick has no PERSISTENCE to hand Aegis the equity
                # the settlement just moved, which a tick's DECISION does. Without
                # this the two persisted equities disagree and R1-b's restart
                # reconciliation halts the campaign. Before the record, so the
                # record's `risk.state_hash` is the state `risk.json` holds.
                self.risk.update_equity(
                    float(mark.equity), now=_equity_mark_time(self.clock.now_ns)
                )
            self._append(
                RecordKind.FUNDING,
                minute_ns,
                self._funding_payload(state, settlement, flow, mark, row, exposure),
            )
            # P1 #2: the record is committed, so the evidence slot that carried
            # it may retire -- in the save AFTER the append, never before. A
            # death between the two leaves a start that finds the record in the
            # log and clears the slot, writing nothing else; a death before the
            # append leaves the slot standing for the re-evidence to work from.
            if ledger.clear_funding_evidence(instant_ns):
                self._save_ledger()
            self.save_state()
        return None

    def _note_funding_risk_mark(self, instant_ns: int) -> None:
        """Bind the saved ledger mark to the exact Aegis state it may replace."""
        ledger = self.position.ledger
        slot = ledger.state.funding_evidence
        if slot is not None and slot["instant_ns"] == instant_ns:
            equity = ledger.state.last_equity
            if equity is None:
                return
            mark_ns = self.clock.now_ns
            mark_at = _equity_mark_time(mark_ns)
            ledger.note_funding_evidence(
                {
                    **slot,
                    "risk_mark": {
                        "before_hash": _risk_hash(self.risk),
                        "after_hash": risk_state_hash(
                            self.risk.equity_mark_snapshot(float(equity), mark_at)
                        ),
                        "at_ns": mark_ns,
                    },
                }
            )

    def _funding_payload(
        self,
        state: MarketState,
        settlement: Any,
        flow: Decimal,
        mark: Any,
        row: Mapping[str, Any],
        perp: Any,
    ) -> dict[str, Any]:
        """One settlement, in enough detail to reconstruct the flow independently.

        ``ledger_effect`` carries all five fields ``reports._ledger_and_funding``
        reads, because that function selects on the presence of the block and
        raises on a missing one; ``funding`` is the ledger's running
        ``net_funding`` after this settlement, which is the series the daily
        report differences to recover the paid/received split.

        ``perp`` is the exposure the flow was charged on, which is not the leg
        held now when the settlement was owed across a flatten (N2).
        """
        ledger = self.position.ledger.state
        return {
            "inputs": {
                "contract_hash": _prefixed(getattr(self.contract, "contract_hash", "")),
                "um_minute_digest": state.perp_digest,
                "spot_minute_digest": state.spot_digest,
                "inputs_hash": _inputs_hash(state),
            },
            "funding": {
                "settlement_id": settlement.settlement_id,
                "settlement_instant": iso_minute(
                    (settlement.instant_ns // MINUTE_NS) * MINUTE_NS
                ),
                "settlement_instant_ns": int(settlement.instant_ns),
                "leg": PERP_LEG,
                "symbol": settlement.symbol,
                "venue_symbol": str(row.get("symbol", "")),
                "side": perp.side.value,
                "rate": str(settlement.rate),
                "mark_price": str(settlement.mark_price),
                "quantity": str(perp.quantity),
                "notional": str(perp.quantity * settlement.mark_price),
                "cash_flow": str(flow),
                # Stated rather than left to the reader's sign convention. A10
                # fixes the cash-flow sign; this says which way it went in words.
                "direction": (
                    "received" if flow > ZERO else "paid" if flow < ZERO else "none"
                ),
                "funding_paid_total": str(ledger.funding_paid),
                "funding_received_total": str(ledger.funding_received),
            },
            "risk": {**_risk_statement(self.risk), "decisions": []},
            "position_after": self._position_block(),
            "ledger_effect": self._ledger_effect(mark.equity),
            "veto_or_rejection": None,
        }

    # ------------------------------------------------------------------
    # liquidation (section 6.7)
    # ------------------------------------------------------------------
    def _liquidation_check(
        self, minute_ms: int, state: MarketState, *, context: str = ""
    ) -> TickOutcome | None:
        """Section 6.7's per-minute touch. Returns an outcome when it fired.

        ``context`` is appended to the record's detail. R1-g's deferral uses it
        to say which recorded minute touched, because it stamps the record on the
        last decided minute rather than that one (`_deferral_safety`).

        Evaluated while HEDGED or PARTIAL and not otherwise: a flat position has
        nothing to liquidate, and section 6.7 names those two states. The
        equity is this minute's own, computed at the minute's mark and marking
        nothing, which is why funding is booked first -- 6.7 exists for
        funding-driven equity erosion, and a check run against yesterday's
        equity would be checking the wrong number.

        Order, and it is the order a crash may interrupt at any point:

        1. evaluate against the recorded minute;
        2. write the LIQUIDATION_TOUCH record, so the log says a touch happened
           BEFORE anything claims a flatten or halts on one;
        3. halt Aegis, so no increase can be planned;
        4. reduce both legs (reductions are permitted while halted, by design);
        5. persist the ledger and write the HALT, which ends the sequence.

        2 before 4 is deliberate. A crash between them leaves a log that says
        "touched, and does not say flattened" over stores that still hold the
        position -- true, and recoverable. The other order would leave a log
        claiming a flatten that the stores show never happened, which is the one
        thing section 9.3 says a log may never do. 2 before 3 is R1-i's: a
        touch record with no HALT after it is what the next start finds and
        finishes (`_complete_interrupted_touch`), before any tick.
        """
        # R1-i: every position with an open leg, not only HEDGED and PARTIAL
        # by name. `liquidation_touched` is per leg, so the leveraged leg is
        # checked whatever the hedge state calls the pair.
        if self._position_is_flat():
            return None
        if valuation_mark(state.mark) is None:
            # A minute with no mark cannot answer 6.7 on a non-flat position, and
            # `complete` already required one, so this is unreachable through
            # `tick`. Refused rather than read as "not touched". R1-l: the
            # valuation's own predicate, so a mark it could not price (NaN, an
            # infinity) is refused here rather than raised from the mark below.
            return self._touch_halt(minute_ms, "liquidation_unknown: the minute has no mark")

        # P1: computed HERE, marked NOWHERE, so the two sides of section 6.7's
        # `equity < Q * mark_high * maintenance_margin_rate` describe the same
        # minute -- reading the ledger's `last_equity` alone compared an equity
        # marked at the PREVIOUS tick against this minute's mark, a sixty-second
        # lag on exactly the quantity section 6.7 exists to watch erode --
        # without the decision moving `last_equity` or `worst_equity`. The
        # identity runs with it, so a violation still refuses the minute with
        # the position DISPUTED, and a touch that has only been decided has
        # not earned a valuation: the flatten below re-marks the minute and
        # tells Aegis, and a crash between this record and that flatten leaves
        # the ledger and Aegis agreeing on the last equity genuinely valued
        # rather than a mark nothing confirmed.
        equity = self.position.touch_equity(state)
        if self.position.state is HedgeState.DISPUTED:
            # Same ordering as the execution and funding branches: the dispute
            # is a ledger mutation and `_touch_halt` terminates the minute, so
            # without this the finding lived only in memory. No equity was
            # marked, so the save persists the finding alone.
            self._save_ledger()
            return self._touch_halt(
                minute_ms, f"identity_violation: {self.position.ledger.disputed}"
            )
        try:
            touched = self.position.liquidation_touched(state, equity=Decimal(equity))
        except Exception as exc:
            return self._touch_halt(minute_ms, f"liquidation_unknown: {exc}")
        if not touched:
            return None

        minute_ns = int(minute_ms) * _MS_TO_NS
        # The flatten below takes the leg at the close of the minute that
        # touched -- where a replay's own tick takes it -- so an owed entry
        # answers no row stamped later (RR-1).
        #
        # R1-i: saved BEFORE Aegis halts, closing the crash window R1-g's
        # review left for this item. The other order persisted the halt first,
        # so a kill between the two restarted halted on the touch with the
        # owed entry unbounded -- and once an operator flattened, the next
        # halted start's `_book_owed_funding` charged the owed leg a row
        # stamped AFTER the touch, which the replay never charges. Bound first,
        # a kill before the halt leaves an unhalted runner whose next tick
        # meets the same recorded minute, touches again and halts; the bound it
        # writes again is the same instant.
        if self.position.ledger.end_owed(state.minute_ns + MINUTE_NS):
            self._save_ledger()
        before = self._position_block()
        self._append(
            RecordKind.LIQUIDATION_TOUCH,
            minute_ns,
            {
                "inputs": {
                    "contract_hash": _prefixed(getattr(self.contract, "contract_hash", "")),
                    "um_minute_digest": state.perp_digest,
                    "spot_minute_digest": state.spot_digest,
                    "inputs_hash": _inputs_hash(state),
                },
                "risk": {**_risk_statement(self.risk), "decisions": []},
                "position_after": before,
                # R1-i: the recorded minute whose book the flatten below fills
                # against. Not always this record's own minute -- R1-g's
                # deferral stamps a touch on the last decided minute -- and a
                # restart that finds the flatten interrupted completes it on
                # exactly this minute's book (`_complete_interrupted_touch`).
                "liquidation": {"touched_minute": iso_minute(int(state.minute_ns))},
                "veto_or_rejection": {
                    "stage": "carry",
                    "label": "liquidation_touch",
                    "detail": (
                        f"equity {equity} against mark {state.mark} at maintenance rate "
                        f"{self.position.config.maintenance_margin_rate}; section 6.7's "
                        f"portfolio and isolated checks{context}"
                    ),
                },
            },
        )
        self.save_state()
        # R1-i: Aegis AFTER the record, not before it. Before R1-i the halt came
        # first, so a process killed between the two restarted halted on a touch
        # the log never mentions -- no record of which minute touched, so
        # nothing could finish the flatten, and the touched position stayed
        # open. Now a kill anywhere from here to the HALT below leaves a touch
        # record with no HALT after it, and the next start finishes the flatten
        # on that minute's book (`_complete_interrupted_touch`) before any tick
        # can run -- so no increase is planned either way.
        self.risk.halt("liquidation_touch")

        outcome = self.position.emergency_reduce(FlattenCause.RISK_HALT, state)
        # Re-marked after the flatten and before the save, so the `ledger_effect`
        # the HALT record carries describes the position the campaign stopped
        # with rather than the one it was touched at.
        flattened = self.position.mark_to_market(state)
        self._save_ledger()
        # R1-i: Aegis is told what the flatten left the account worth, as the
        # operator flatten tells it, so the two persisted equities agree. R1-b
        # left this path disclosed as the one that did not: the halt below
        # masked the disagreement until the touch was resumed, and then the
        # next start raised an equity dispute out of an ordinary liquidation.
        # The crash harness met it on every restart across a touch.
        if self._ledger_may_speak():
            self.risk.update_equity(float(flattened.equity))
        # A liquidation flatten moves the hedge and then HALTS, so unlike every
        # other position change there is no next minute to refresh the gauges at.
        # Without this `chimera_demo_hedge_state{state="HEDGED"}` stays 1 for as
        # long as the process is scraped, on a position that is flat -- an
        # operator reading the dashboard during the incident sees a live hedged
        # position that no longer exists. The operator `flatten` command guards
        # the same hazard for the same reason.
        self.telemetry.on_position(self.position)
        # `_halt` writes the HALT record, enters the state and publishes the
        # Aegis series. Reached through it rather than repeated here so the
        # runner keeps exactly one place that halts and one telemetry emission
        # for it; `risk.halt` above has already run, and `_halt` does not repeat
        # it.
        self._halt(
            f"liquidation_touch: {outcome.detail}",
            # Built here, after `_save_ledger`, so the record describes the file.
            # `_if_readable`, for the same reason and in the same case: where
            # `_save_ledger` took its UNREADABLE skip there is no file for the
            # record to describe, and a block built from the placeholder would
            # describe one that does not exist.
            ledger_effect=self._ledger_effect_if_readable(
                self.position.ledger.state.last_equity
            ),
        )
        return TickOutcome(
            minute_ms,
            self.state,
            RecordKind.LIQUIDATION_TOUCH,
            detail="liquidation_touch",
            record_hash=self.last_record_hash,
        )

    def _touch_halt(self, minute_ms: int, reason: str) -> TickOutcome:
        """Section 7.2's liquidation rule: unknown on a non-flat position is refused."""
        self._halt(reason)
        return TickOutcome(minute_ms, self.state, RecordKind.HALT, detail=reason)

    def _target_to_act_on(self, target: HedgeTarget) -> HedgeTarget:
        """What the position is actually asked for, which is not the raw target.

        Section 6.4 fixes v1's rebalance policy: "correction of imbalance from
        partial fills and rounding only. There is deliberately **no periodic
        strategy rehedge**."

        The rule re-sizes every minute, because `hedge_quantity` is a function of
        the current book and the book moves. Handing that straight to
        `HedgedPosition.plan` would re-hedge on every tick -- which is exactly
        the periodic rehedge section 6.4 forbids, and which the 48-hour
        acceptance run demonstrated is not merely inelegant: it placed two orders
        a minute until Aegis's rate limiter halted the campaign, correctly, at
        minute 201.

        So the runner acts on the ENTRY and the EXIT, and holds in between:

        * flat and the rule wants a position -> open at the rule's size;
        * holding and the rule wants nothing -> close;
        * holding and the rule still wants something -> hold what is held, and
          let `correct()` deal with any imbalance.

        The rule's own target is still recorded in full on every minute, so the
        log shows what it wanted even on the minutes the runner did not act.
        """
        held = self.position.leg(SPOT_LEG).quantity
        if target.quantity == ZERO or held == ZERO:
            return target
        return HedgeTarget(held)

    # ------------------------------------------------------------------
    # the paths that are not a decision
    # ------------------------------------------------------------------
    def _incomplete(self, minute_ms: int, state: MarketState) -> TickOutcome:
        """Section 2.2: log INCOMPLETE_STATE, run the stale check, back to READY.

        No rule evaluates. The minute is marked processed because it HAS been
        processed -- the answer for it is "the feed could not say" -- and a
        cursor that stuck here would replay the gap for ever.
        """
        minute_ns = int(minute_ms) * _MS_TO_NS
        record_hash = self._append(
            RecordKind.INCOMPLETE_STATE,
            minute_ns,
            {
                "inputs": {
                    "contract_hash": _prefixed(getattr(self.contract, "contract_hash", "")),
                    "um_minute_digest": state.perp_digest,
                    "spot_minute_digest": state.spot_digest,
                    "inputs_hash": _inputs_hash(state),
                },
                "veto_or_rejection": {
                    "stage": "feed",
                    "label": "incomplete_state",
                    "detail": ", ".join(state.missing),
                },
            },
        )
        self.cursor.mark_processed(minute_ms)
        self.save_state()
        if self.risk.state.halted:
            self._enter(RunnerState.HALT)
            self.halt_reason = self.risk.state.halt_reason
        else:
            self._enter(RunnerState.READY)
        return TickOutcome(
            minute_ms,
            self.state,
            RecordKind.INCOMPLETE_STATE,
            detail=", ".join(state.missing),
            record_hash=record_hash,
        )

    def _ledger_effect(self, equity: Any) -> dict[str, str]:
        """Section 9.1's ``ledger_effect`` block, from the carry ledger.

        One builder, and now genuinely the only one: `_funding_payload` and
        `_decision_payload` used to inline their own copy of these five keys, so
        the guard below reached only half the records that carry the block. Both
        already hold the `CarryMark` this needs, so they call it now. The daily report derives
        the whole cost and equity series from this block alone
        (`reports._ledger_and_funding`, which deliberately never reads
        `carry_ledger.json`). A record that moves the ledger and omits the block
        is a booking with no evidence: an operator flatten used to move fees,
        slippage and realised PnL and leave the log's last `ledger_effect` at its
        pre-flatten values, so the close's economics were reported nowhere -- and
        on the liquidation path, which always halts, nowhere ever.
        """
        if equity is None:
            # Never `str(None)`. The decision log is append-only and
            # `reports._ledger_and_funding` pushes this field through `_decimal`,
            # so one record carrying the text "None" makes the whole day's report
            # refuse for ever. A caller that has no equity to report has no
            # `ledger_effect` to write, and finding that out here is better than
            # finding it out in an auditor's report.
            raise RunnerError(
                "a ledger_effect needs an equity; the position has not been marked, so "
                "there is no equity to record and this record must not carry the block"
            )
        if not self._ledger_may_speak():
            # The mirror of `CarryLedger.save`'s refusal, and for the same
            # reason. A ledger that may not speak is represented by a placeholder
            # holding `free_cash == capital`, no position and no accruals, so
            # every term below would be this object's default rather than
            # anything a file holds: `funding` and `slippage` in particular
            # exist in no other store, so the block would report a settlement
            # that did happen as zero and cumulative slippage as having gone
            # BACKWARDS. `reports._ledger_and_funding` derives the whole day's
            # cost and equity series from this block alone, so writing it once
            # makes the report adopt economics no valid persisted ledger holds
            # -- and the log is append-only, so it stays adopted.
            #
            # Refusing here rather than in each caller makes the guard total:
            # this is the only builder of the block, and a caller that has an
            # unreadable ledger has no economics to report at all.
            raise RunnerError(
                f"the carry ledger at {self.position.ledger.path} is not entitled to "
                f"speak for this campaign ({self._ledger_state_complaint()}); a "
                "ledger_effect built from it would assert economics no persisted ledger "
                "holds. Restore the file from a copy at least as recent as the log's "
                "last ledger_effect and FUNDING records, BEFORE running flatten "
                "(docs/demo_runbook.md, section 6)."
            )
        ledger = self.position.ledger.state
        return {
            "fees": str(ledger.fees),
            "slippage": str(ledger.slippage),
            "funding": str(ledger.net_funding),
            "realised": str(ledger.realised),
            "equity": str(equity),
        }

    def _ledger_effect_if_readable(self, equity: Any) -> dict[str, str] | None:
        """The block, or ``None`` when there is no ledger entitled to assert one.

        For the callers that must still act while the ledger may not speak. An operator
        `flatten` reduces real exposure and a liquidation touch has already
        flattened, and neither may be turned into a refusal because the file on
        disk is corrupt: `tools/demo_run.py` wraps neither in `except
        RunnerError`, so refusing would be a traceback with the legs already
        moved -- the exact shape `_save_ledger` exists to prevent.

        Omitting the key is a supported state rather than a new one: `_halt`
        already writes records without it, `reports._ledger_and_funding` selects
        on presence, and `_save_ledger` skips the same case, so the record and
        the file agree that this cycle's economics were never booked anywhere.
        """
        if not self._ledger_may_speak():
            return None
        return self._ledger_effect(equity)

    def _halt(
        self, reason: str, *, ledger_effect: Mapping[str, str] | None = None
    ) -> RunnerState:
        """Enter HALT and write the record. Idempotent on the reason.

        The FIRST reason is kept. A halt that renamed itself as later symptoms
        arrived would lose the cause an operator needs.

        ``ledger_effect`` is passed by exactly one caller -- section 6.7's
        liquidation flatten -- and by no other. It is no longer the only halt
        that BOOKS before it halts: F10 made every booking halt persist first,
        so several sites now stop with the ledger durable and the block
        withheld. Putting the
        block on every halt was wrong twice. Most halts run BEFORE the tick's
        `mark_to_market` and before `_save_ledger`, so the block would have
        carried `last_equity` of ``None``, and `reports._ledger_and_funding`
        selects every record that has the block and pushes its equity through
        `_decimal`: a halt on a campaign's first minutes made the whole day's
        report refuse, and the day a campaign halted is the day whose report is
        wanted.

        The second reason has since been half-repaired and is recorded here
        rather than quietly dropped. It used to be that the block "would also
        have asserted fees and slippage that no file held, because those halts
        return before the ledger is persisted". F10 reversed that: the halts
        that BOOK now persist the ledger before they halt, so the file is ahead
        of the log rather than behind it. The block is still withheld, for the
        first reason alone -- most of those sites halt before the minute's
        `mark_to_market`, so there is no equity to report -- and the consequence
        is that a
        booked-and-persisted dispute halt leaves its economics on disk and out of
        the day's report until the next record carries a block. That is a
        disclosed gap, not an assertion of anything false, and it is the
        conservative direction: the report says less than the file holds rather
        than more.
        """
        if self.state is RunnerState.HALT and self.halt_reason:
            return self.state
        self._enter(RunnerState.HALT)
        self.halt_reason = reason
        if not self.risk.state.halted:
            self.risk.halt(reason)
        try:
            self._append(
                RecordKind.HALT,
                self._minute_ns(),
                {
                    "veto_or_rejection": {
                        "stage": "runner",
                        "label": "halt",
                        "detail": reason,
                    },
                    # What was held when the campaign stopped. Without it a halt
                    # that FOLLOWS a reduction -- section 6.7's liquidation
                    # flatten is the one that must -- leaves the log saying the
                    # position was touched at its full size and never saying it
                    # was closed, so the flattened position is invisible in the
                    # evidence. Reading the stores would answer it; the log is
                    # what an audit reads.
                    "position_after": self._position_block(),
                    # And what the ledger held, when the caller has just booked
                    # and persisted one. Section 6.7's liquidation flatten is the
                    # only halt that does.
                    **({"ledger_effect": dict(ledger_effect)} if ledger_effect else {}),
                },
            )
            self.save_state()
        except Exception:  # pragma: no cover - a log failure must not mask the halt
            logger.critical("HALT (%s) could not be written to the decision log", reason)
        # After the record and the state file, never before: every `_halt` path
        # returns before REPORTING, so this is the only place the Aegis series
        # can learn that the engine is halted.
        self.telemetry.on_halt(self.risk)
        logger.critical("Runner HALTED: %s", reason)
        return self.state

    # ------------------------------------------------------------------
    # operator commands
    # ------------------------------------------------------------------
    def flatten(
        self, note: str, *, replay_action: Mapping[str, str] | None = None
    ) -> TickOutcome:
        """Reduce to flat. Permitted while halted; that is what HALT is for.

        **R1-i.** Reached from the CLI through the ordinary `start()` -- the one
        a restarted service runs -- and never through `start(allow_dirty=True)`,
        which used to persist the spurious Aegis halt "allow_dirty was requested
        for a CAMPAIGN profile" on every CAMPAIGN flatten. A genuinely dirty
        tree still halts at SELF_CHECK, exactly as `run` would, and the flatten
        still reduces: reducing exposure is permitted while halted.

        Two records. The ``requested`` OPERATOR record is appended before either
        leg moves, so a process killed mid-flatten leaves the command and the
        operator's note in the log and the next start reports the unfinished
        request; the completion record carries what the legs and the ledger hold
        afterwards, as the single record always did.
        """
        note = (note or "").strip()
        if not note:
            raise RunnerError(
                "flatten requires an operator note; an unexplained flatten "
                "is an unexplained position change"
            )
        self._require_active("flatten")
        minute = self.cursor.last_minute_processed
        if minute is None:
            raise RunnerError("nothing has been processed yet, so there is nothing to flatten")
        # Prove the record is writable BEFORE the legs move, for the same reason
        # `resolve` does: on a forged log `start()`'s halt swallows the open
        # failure, so `_append` raised `DecisionLogTailError` -- not a
        # `RunnerError`, so the CLI showed a traceback -- AFTER both legs had
        # been flattened, with nothing in the log to say a flatten happened.
        self._require_recordable("flatten")
        state = self.cursor.state_for(minute, now_ns=self.clock.now_ns)
        attribution = _attribution(replay_action)
        seq = self._operator_requested(
            "flatten", note, {"position_before": self._position_block(), **attribution}
        )
        # The book, before the orders: a flatten from a fresh process otherwise
        # sent both reduce-only orders against a model holding no quote.
        self.position.install_quote(state)
        outcome = self.position.emergency_reduce(FlattenCause.RISK_HALT, state)
        # Marked BEFORE the ledger is persisted, so the equity that reaches the
        # record is the flattened position's and is the one on disk.
        #
        # R1-l: unless it cannot be valued. The minute a flatten runs on is the
        # last PROCESSED one, which may be incomplete; a perpetual leg that did
        # not reach flat on a minute with no usable mark has no equity to state,
        # and it is never valued at the close instead. The reduction has
        # already been sent and is not undone by that: the ledger is still
        # saved and the completion record still written, but nothing is marked
        # -- the ledger keeps its last real equity and Aegis is told nothing new
        # (so the two persisted equities still agree). The reduction did book
        # real fees, slippage and realised PnL into the ledger saved below,
        # though, and every saved ledger is quoted by the record that follows
        # it: `_state_ahead_of_log` reads the log's last `ledger_effect` against
        # the file, so a completion record without the block would be read at
        # every later start as a crash. The block therefore carries those
        # cumulative figures with the last equity that was genuinely valued, and
        # claims nothing newer. The next minute that can value the position marks
        # it.
        try:
            mark = self.position.mark_to_market(state)
        except ValuationUnknown as exc:
            logger.warning(
                "flatten on %s valued nothing: %s", iso_minute(int(minute) * _MS_TO_NS), exc
            )
            mark = None
        self._save_ledger()
        # Aegis is told what the flatten left the account worth, through the
        # same single writer the tick uses, and only when the ledger the number
        # came from is entitled to speak -- otherwise the two persisted equities
        # disagree and R1-b's restart reconciliation halts the campaign.
        if mark is not None and self._ledger_may_speak():
            self.risk.update_equity(float(mark.equity))
        # No mark: the equity is the ledger's last VALUED one, never a figure
        # computed here. A ledger that was never valued has none to repeat, and
        # then the block is left out, as it is for a ledger that may not speak.
        equity = self.position.ledger.state.last_equity if mark is None else mark.equity
        effect = None if equity is None else self._ledger_effect_if_readable(equity)
        record_hash = self._append(
            RecordKind.OPERATOR,
            int(minute) * _MS_TO_NS,
            {
                "operator": {
                    "command": "flatten",
                    "note": note,
                    "phase": "completed",
                    "request_seq": seq,
                    **attribution,
                },
                "position_after": self._position_block(),
                # Omitted, not zeroed, when the ledger may not speak (or was
                # never valued): the flatten still happens, and its economics
                # were persisted nowhere, so the record says nothing about them.
                **({"ledger_effect": effect} if effect is not None else {}),
            },
        )
        self.save_state()
        # A flatten moves the hedge without a tick, so the position gauges would
        # otherwise keep showing the pre-flatten size until the next minute.
        self.telemetry.on_position(self.position)
        return TickOutcome(
            minute,
            self.state,
            RecordKind.OPERATOR,
            detail=outcome.detail,
            record_hash=record_hash,
        )

    def resume(
        self, note: str, *, replay_action: Mapping[str, str] | None = None
    ) -> TickOutcome:
        """Leave HALT by an explicit operator action, and only by one.

        **R1-i: what `resume` refuses.** It clears a HALT whose cause is over. It
        does not clear a DISPUTE -- each has exactly one clearing path, a named
        `resolve` -- and it does not clear a halt whose cause still stands:

        * a dispute on either leg's store, in Aegis's reconciliation map, or in
          the carry ledger (`standing_disputes` names the `resolve` for each);
        * R1-b's equity dispute (`resolve --equity`), which the next start would
          raise again from the same two files;
        * R1-c's continuity seal (nothing it cleared could be persisted);
        * a persistence failure in the emergency record (`resolve --emergency`);
        * a ledger that may not speak for the campaign (restore it first);
        * this start's own SELF_CHECK refusal (a dirty tree on a campaign);
        * an engaged kill switch (remove the file, then start again);
        * a start that never reached RECOVER's `reconstruct()`.

        **R1-i: the order.** The ``requested`` OPERATOR record, then Aegis's
        durable `resume()`, then the RESUME record. The old order -- persist,
        then append -- left a crash window in which `risk.json` was running and
        the log's last statement about it was still the HALT, which R1-c reads,
        correctly, as a halt cleared behind the log's back and SEALS: an
        unclearable dispute out of an ordinary resume. Now a kill before the
        persist leaves the campaign halted with the request on record, and a
        kill after it leaves it running with the request on record; either way
        the next start reports the unfinished request (`OPERATOR_INCOMPLETE`),
        and the original halt reason is on disk until the request that clears it
        is.
        """
        note = (note or "").strip()
        if not note:
            raise RunnerError("resume requires an operator note stating what was checked")
        self._require_active("resume")
        if self.state is not RunnerState.HALT:
            raise RunnerError("the runner is not halted; there is nothing to resume from")
        if self.risk.continuity_disputed:
            raise RunnerError(
                "cannot resume: Aegis is sealed by an R1-c continuity dispute "
                f"({self.risk.state.halt_reason}). Nothing it would clear can be "
                "persisted; see the RECOVERY record and `resolve --risk-state`"
            )
        if not self._ledger_may_speak():
            raise RunnerError(
                f"cannot resume: {self._ledger_state_complaint()}. Restore the ledger from a "
                "copy at least as recent as the log's last ledger_effect and FUNDING "
                "records, then start again -- resuming cannot make the file hold what it "
                "does not. Restore BEFORE running `flatten`: a flatten while the ledger is "
                "muted moves the legs and writes no ledger."
            )
        disputes = self.standing_disputes()
        if disputes:
            named = "; ".join(
                f"`resolve {selector}` for {what}" for selector, what in disputes
            )
            raise RunnerError(
                f"cannot resume: a dispute stands, and a dispute is cleared by its own "
                f"`resolve`, never by `resume`: {named}. Nothing has been changed."
            )
        if self._self_check_problem is not None:
            raise RunnerError(
                "cannot resume: this start was refused at SELF_CHECK "
                f"({self._self_check_problem})"
            )
        # A fresh look, level-triggered as every look is: the switch may have
        # been removed since this process started, and it may not have been.
        if self.risk.check_kill_switch():
            raise RunnerError(
                "cannot resume: the kill switch is engaged. Remove the KILL_SWITCH file and "
                "run the command again; nothing has been changed."
            )
        if not self._reconstructed:
            raise RunnerError(
                f"cannot resume: this start halted before RECOVER could check the position "
                f"({self.halt_reason}). Nothing has been changed."
            )
        self._require_recordable("resume")
        cleared = self.risk.state.halt_reason or self.halt_reason or ""
        attribution = _attribution(replay_action)
        seq = self._operator_requested("resume", note, {"cleared": cleared, **attribution})
        self.risk.resume()
        record_hash = self._append(
            RecordKind.RESUME,
            self._minute_ns(),
            {
                "operator": {
                    "command": "resume",
                    "note": note,
                    "cleared": cleared,
                    "phase": "completed",
                    "request_seq": seq,
                    **attribution,
                }
            },
        )
        self.halt_reason = None
        # R1-f: a stall the log left open is still open after a resume.
        self._enter(RunnerState.FEED_STALLED if self._feed_stall_open() else RunnerState.READY)
        self.save_state()
        return TickOutcome(
            self.cursor.last_minute_processed or 0,
            self.state,
            RecordKind.RESUME,
            record_hash=record_hash,
        )

    def _operator_completed(
        self, command: str, note: str, seq: int, details: Mapping[str, Any]
    ) -> str:
        """The completion record of a `resolve`: what it did, and what still stands."""
        record_hash = self._append(
            RecordKind.OPERATOR,
            self._minute_ns(),
            {
                "operator": {
                    "command": command,
                    "note": note,
                    "phase": "completed",
                    "request_seq": seq,
                    **dict(details),
                    "still_disputed": [
                        {"resolve": selector, "dispute": what}
                        for selector, what in self.standing_disputes()
                    ],
                },
                "position_after": self._position_block(),
            },
        )
        self.save_state()
        return record_hash

    def _outcome(self, record_hash: str) -> TickOutcome:
        return TickOutcome(
            self.cursor.last_minute_processed or 0,
            self.state,
            RecordKind.OPERATOR,
            record_hash=record_hash,
        )

    def resolve(self, symbol: str, note: str) -> TickOutcome:
        """`resolve --symbol`: clear one leg's reconciliation dispute, with a note.

        **What is adopted.** ``resolve_reconciliation(symbol, adopted, note)``
        takes the position the operator has decided is the true one, and this
        build adopts the LOCAL one: the venue here is ``DryRunFuturesVenue``,
        which reports from state this process itself wrote, so "the venue's
        view" is not independent evidence. Adopting local leaves the position
        exactly as the stores record it and clears only the dispute flags and
        the orders the dispute froze; the operator's note is the evidence. A
        build with a real venue must revisit this line.

        **R1-i.** It clears THIS dispute wherever it is held -- the leg's store,
        Aegis's reconciliation map and the carry ledger's
        ``{leg}_reconciliation_mismatch`` -- and refuses when the named symbol
        holds none of them: a resolve is never run in the hope that it clears
        whatever it finds. The ``requested`` record precedes every write, and
        the completion record names anything that still stands afterwards.
        """
        note = (note or "").strip()
        if not note:
            raise RunnerError("resolve requires an operator note stating what was checked")
        # A fresh CLI process has no recorded instant. Establish that the
        # action could be recorded before even consulting an active position.
        self._require_recordable("resolve")
        legs = {
            self.position.config.spot_symbol: (SPOT, self.position.spot),
            self.position.config.perp_symbol: (PERP, self.position.perp),
        }
        if symbol not in legs:
            raise RunnerError(
                f"{symbol!r} is not one of this position's legs ({sorted(legs)})"
            )
        leg_name, executor = legs[symbol]
        if self.risk.continuity_disputed:
            raise RunnerError(
                "cannot resolve a reconciliation dispute while Aegis is sealed by an R1-c "
                "continuity dispute: Aegis's copy of it could not be cleared on disk. "
                "Nothing has been changed."
            )
        store_dispute = executor.store.state.disputed.get(symbol)
        aegis_dispute = self.risk.state.reconciliation_disputed.get(symbol)
        ledger = self.position.ledger.disputed
        ledger_dispute = (
            ledger
            if ledger is not None and ledger.startswith(f"{leg_name}_reconciliation_mismatch")
            else None
        )
        if not (store_dispute or aegis_dispute or ledger_dispute):
            raise RunnerError(
                f"there is no reconciliation dispute on {symbol} to resolve: its store, Aegis "
                "and the carry ledger hold none. Nothing has been changed."
            )
        adopted = executor.position(symbol)
        seq = self._operator_requested(
            "resolve",
            note,
            {
                "selector": "symbol",
                "symbol": symbol,
                "adopted_side": adopted.side.value,
                "adopted_qty": str(adopted.quantity),
                "clearing": {
                    "store": store_dispute,
                    "aegis": aegis_dispute,
                    "ledger": ledger_dispute,
                },
            },
        )
        executor.resolve_reconciliation(symbol, adopted, note)
        # Aegis keeps its own copy (section 7.2: "cleared only by operator
        # note"); leaving it would veto increases over a dispute nothing records.
        if aegis_dispute is not None:
            self.risk.note_reconciliation(symbol, None)
        if ledger_dispute is not None:
            self.position.ledger.resolve(note, now_ns=self.clock.now_ns)
            self._save_ledger()
        # The position as the stores and the ledger now describe it: anything
        # else the restart checks find is named in the completion record.
        self.position.reconstruct()
        record_hash = self._operator_completed(
            "resolve",
            note,
            seq,
            {
                "selector": "symbol",
                "symbol": symbol,
                "adopted_side": adopted.side.value,
                "adopted_qty": str(adopted.quantity),
            },
        )
        return self._outcome(record_hash)

    def resolve_ledger(self, kind: str, note: str) -> TickOutcome:
        """`resolve --ledger KIND`: clear one carry-ledger dispute, or refuse.

        R1-i: "re-books what it must, refuses what it cannot". The kinds are
        :data:`LEDGER_DISPUTES`:

        ``ledger_store_mismatch``
            The stores moved and the ledger's save did not (a process killed in
            an execution or flatten window). The stores are the authority for
            the position, and the executors' own cumulative fees and realised
            PnL are the authority for those: the ledger is moved to them by
            `HedgedPosition.rebook_from_stores`. The one quantity no executor
            accumulates -- the lost cycle's measured slippage -- is NOT invented:
            it is booked as zero and the record says it is unknown. Slippage is
            measured, not spent (amendment A12), so free cash and equity are
            exact.
        ``funding_booking_torn``
            The perpetual executor booked a settlement and the ledger's save did
            not follow. The flow is the executor's own, read back as the
            difference of the two ledgers' paid and received totals, for exactly
            one torn instant (more than one cannot be split). Aegis's funding
            streak is noted too, but only when the log PROVES Aegis never saw
            the settlement; otherwise the command refuses.
        ``stale_leg``
            A leg's last observation lags the other's. Both legs were observed
            by this start's reconciliation, so both are marked at one instant.
        ``asymmetric_close``
            One leg did not flatten. Once `flatten` has brought the legs level,
            the ledger is reconciled to them and the dispute cleared; while they
            differ it refuses.

        Every other kind is refused and left exactly as it is, naming the fact
        no file can supply. The dispute must be the one the ledger holds: a
        resolve that named a different kind would be run in the hope of
        clearing whatever it finds.
        """
        note = (note or "").strip()
        if not note:
            raise RunnerError("resolve requires an operator note stating what was checked")
        self._require_active("resolve --ledger")
        if kind not in LEDGER_DISPUTES:
            raise RunnerError(
                f"{kind!r} is not a carry-ledger dispute kind ({sorted(LEDGER_DISPUTES)})"
            )
        if kind == "ledger_behind_log":
            held = self._ledger_regression
        else:
            held = self.position.ledger.disputed
            if held is not None and ledger_dispute_kind(held) != kind:
                raise RunnerError(
                    f"the carry ledger is disputed on {held!r}, not {kind!r}. A resolve "
                    "clears the dispute it names; nothing has been changed."
                )
        if held is None:
            raise RunnerError(
                f"the carry ledger holds no {kind!r} dispute. Nothing has been changed."
            )
        action = LEDGER_DISPUTES[kind]
        if action != REBOOK:
            raise RunnerError(
                f"cannot resolve {kind!r}: it would need {action}. Re-deriving it would be "
                "a guess, so the dispute stands and nothing has been changed. Restore the "
                "affected file from a copy taken after the log's last record that quotes "
                "it (docs/demo_runbook.md, section 6)."
            )
        if self.risk.continuity_disputed:
            raise RunnerError(
                "cannot re-book while Aegis is sealed by an R1-c continuity dispute: the "
                "equity the re-book hands Aegis could not be persisted. Nothing has been "
                "changed."
            )
        if not self._ledger_may_speak():
            raise RunnerError(
                f"cannot re-book: {self._ledger_state_complaint()}. Nothing has been changed."
            )
        self._require_recordable("resolve --ledger")
        # The re-booked position is marked at the minute the crash left in
        # doubt -- the next undecided one, the minute triage re-ticks -- because
        # that is the mark the uninterrupted run made with this same position:
        # the crashed minute's own tick, or, after a lost flatten save, a flat
        # position whose equity is its cash at any minute. A mark at the last
        # DECIDED minute would put an equity into the ledger's worst and into
        # Aegis's peak that no uninterrupted run ever recorded. Without a
        # complete recorded minute there, nothing is marked: the ledger's
        # persisted mark and Aegis's equity stay equal, and the next tick marks.
        pending = self.cursor.next_minute_ms()
        state: MarketState | None = None
        if pending is not None:
            try:
                candidate = self.cursor.state_for(pending, now_ns=self.clock.now_ns)
            except Exception:
                candidate = None
            if candidate is not None and candidate.complete:
                state = candidate
        plan = self._rebook_plan(kind)
        seq = self._operator_requested(
            "resolve-ledger",
            note,
            {"selector": "ledger", "kind": kind, "clearing": held, **plan},
        )
        self.position.ledger.resolve(note, now_ns=self.clock.now_ns)
        booked = self._apply_rebook(kind, plan, state)
        equity = self.position.ledger.state.last_equity
        if state is not None:
            equity = self.position.mark_to_market(state).equity
            if kind == "funding_booking_torn":
                self._note_funding_risk_mark(int(booked["instant_ns"]))
        self._save_ledger()
        if state is not None and self._ledger_may_speak():
            self.risk.update_equity(float(equity), now=_equity_mark_time(self.clock.now_ns))
        # The restart checks, run again on what the files now hold. A dispute
        # they find is held in memory -- as at any start -- and named in the
        # completion record; it is not written into the ledger.
        self.position.reconstruct()
        record_hash = self._append(
            RecordKind.OPERATOR,
            self._minute_ns(),
            {
                "operator": {
                    "command": "resolve-ledger",
                    "note": note,
                    "phase": "completed",
                    "request_seq": seq,
                    "selector": "ledger",
                    "kind": kind,
                    "rebook": booked,
                    "still_disputed": [
                        {"resolve": selector, "dispute": what}
                        for selector, what in self.standing_disputes()
                    ],
                },
                "position_after": self._position_block(),
                **(
                    {"ledger_effect": effect}
                    if equity is not None
                    and (effect := self._ledger_effect_if_readable(equity)) is not None
                    else {}
                ),
            },
        )
        self.save_state()
        return self._outcome(record_hash)

    def _rebook_plan(self, kind: str) -> dict[str, Any]:
        """What a re-book will do, decided before anything moves. Refuses by raising."""
        position = self.position
        if kind in ("ledger_store_mismatch", "asymmetric_close"):
            if kind == "asymmetric_close" and position.imbalance() != ZERO:
                raise RunnerError(
                    f"cannot resolve asymmetric_close: the legs still differ by "
                    f"{position.imbalance()}. `flatten` first, so that one quantity "
                    "describes the position again; nothing has been changed."
                )
            try:
                levels = position.rebook_plan()
            except Exception as exc:
                raise RunnerError(f"cannot re-book {kind}: {exc}. Nothing has been changed.")
            opens = None
            last = None
            for record in self._log_records():
                if record.get("kind") == RecordKind.DECISION.value:
                    last = record.get("position_after")
            crashed = self.cursor.next_minute_ms()
            if levels["opens_position"]:
                # The ledger holds no open instant for a position the stores hold.
                # Only a tick opens a position from flat, the ledger is saved
                # before every DECISION, and the last DECISION left the position
                # flat -- so the position came into existence in the next
                # undecided minute's tick, at that minute's close. (HALT and
                # STARTUP records after the crash echo the stores, so they are
                # not what says what the last DECIDED minute held.)
                if isinstance(last, Mapping) and (
                    str(last.get("spot_qty")) != "0" or str(last.get("perp_qty")) != "0"
                ):
                    raise RunnerError(
                        "cannot re-book: the stores hold a position the ledger has no open "
                        "instant for, and the last decided minute was not flat, so when it "
                        "was opened is unknowable. Nothing has been changed."
                    )
                if crashed is None:
                    raise RunnerError("cannot re-book: no minute follows the last decided one")
                opens = int(crashed) * _MS_TO_NS + MINUTE_NS
            return {
                "levels": levels,
                "open_instant_ns": opens,
                "correction": self._rebooked_correction(crashed),
            }
        if kind == "funding_booking_torn":
            try:
                torn = position.torn_funding_plan()
            except Exception as exc:
                raise RunnerError(
                    f"cannot re-book the torn settlement: {exc}. Nothing has been changed."
                )
            instant = int(torn["instant_ns"])
            row = self._settlement_row(instant)
            if row is None:
                raise RunnerError(
                    "cannot re-book the torn settlement: the recorder holds no settlement row "
                    f"for {instant}, so its rate is unknowable. Nothing has been changed."
                )
            try:
                settlement = settlement_from_row(
                    row,
                    position_symbol=position.config.perp_symbol,
                    venue_symbol=_venue_symbol(self.contract),
                )
            except Exception as exc:
                raise RunnerError(
                    f"cannot re-book the torn settlement: its row cannot be read ({exc}). "
                    "Nothing has been changed."
                ) from exc
            _opened, exposure = position.funding_exposure(instant)
            # Whether Aegis already counted it: proved one way or the other
            # from the ledger's record of the guard before it, or refused.
            # Counting it twice would move the streak that vetoes increases on
            # a settlement that happened once.
            verdict = self._aegis_funding_verdict(instant, exposure.side, settlement.rate)
            if verdict is None:
                raise RunnerError(
                    "cannot re-book the torn settlement: whether Aegis already counted it in "
                    "its funding streak is not provable (the carry ledger holds no record of "
                    "Aegis's funding guard before this settlement -- a ledger written before "
                    "chimera.carry-ledger/3 -- or Aegis's guard is neither that record nor "
                    "that record carried through this one settlement). Nothing has been "
                    "changed."
                )
            return {
                "torn": torn,
                "rate": str(settlement.rate),
                "side": exposure.side.value,
                "aegis": verdict,
            }
        if kind == "stale_leg":
            return {"marked_at_ns": position.remark_plan()}
        raise RunnerError(f"no re-book is defined for {kind!r}")  # pragma: no cover

    def _rebooked_correction(self, crashed: int | None) -> dict[str, Any] | None:
        """Section 6.3's correction for a position the crash left one-legged.

        A crash between the legs' saves leaves a PARTIAL the ledger never saw,
        and so no correction on record. What the correction would have been is
        determined, not guessed: the crashed tick is the next undecided minute,
        which is where `apply` would have started the clock (its close), and the
        leg that MOVED -- whose level in its store differs from the level the
        ledger booked before the lost save -- is the one that reached the
        cycle's target. When both legs moved, or neither did, the target is not
        determined and none is recorded: the correction then only ever REDUCES
        the larger leg to the smaller, which can never add exposure.
        """
        spot_leg = self.position.leg(SPOT_LEG)
        perp_leg = self.position.leg(PERP_LEG)
        if spot_leg.quantity == perp_leg.quantity or crashed is None:
            return None
        booked = self.position.ledger.state
        moved = [
            leg.quantity
            for leg, level in (
                (spot_leg, booked.spot_principal),
                (perp_leg, booked.perp_margin),
            )
            if leg.quantity * leg.entry_price != level
        ]
        target: Decimal | None = None
        if len(moved) == 1 and moved[0] > ZERO:
            target = moved[0]
        return {
            "started_ns": int(crashed) * _MS_TO_NS + MINUTE_NS,
            "target": None if target is None else str(target),
        }

    def _apply_rebook(
        self, kind: str, plan: Mapping[str, Any], state: MarketState | None
    ) -> dict[str, Any]:
        position = self.position
        if kind in ("ledger_store_mismatch", "asymmetric_close"):
            booked = position.rebook_from_stores(
                open_instant_ns=plan["open_instant_ns"], correction=plan["correction"]
            )
            return {**booked, "slippage": "unknown: not accumulated by any executor"}
        if kind == "funding_booking_torn":
            torn = plan["torn"]
            flow = position.rebook_torn_funding()
            if plan["aegis"] == "missed":
                self.risk.note_funding_settlement(
                    position.config.perp_symbol,
                    PositionSide(plan["side"]),
                    float(Decimal(plan["rate"])),
                )
            return {
                "instant_ns": int(torn["instant_ns"]),
                "cash_flow": str(flow),
                "aegis": plan["aegis"],
            }
        if kind == "stale_leg":
            position.remark_legs(int(plan["marked_at_ns"]))
            return {"marked_at_ns": int(plan["marked_at_ns"])}
        raise RunnerError(f"no re-book is defined for {kind!r}")  # pragma: no cover

    def _settlement_row(self, instant_ns: int) -> Mapping[str, Any] | None:
        """The recorded settlement row stamped at ``instant_ns``, if the recorder has one."""
        try:
            rows = list(self.cursor.settlements())
        except Exception:
            return None
        for row in rows:
            try:
                if int(row[_SETTLEMENT_FIELD]) * _MS_TO_NS == int(instant_ns):
                    return row
            except (KeyError, TypeError, ValueError):
                continue
        return None

    def _aegis_funding_verdict(self, instant_ns: int, side: Any, rate: Any) -> str | None:
        """Whether Aegis's funding guard already holds the torn settlement.

        ``"counted"`` or ``"missed"`` when proved, ``"unmoved"`` when noting it
        moves nothing, and ``None`` -- which refuses the re-book -- otherwise.

        The proof is the carry ledger's ``aegis_funding_before``: the guard
        (``funding_adverse_streak``, ``funding_halt``) as it stood before THIS
        settlement, saved by `_settle_funding` before the executor booked it and
        cleared only in the save that books it into the ledger. The settlement
        itself is carried through the real
        :meth:`~chimera.risk.RiskEngine.note_funding_settlement` on a detached
        engine; Aegis's live guard must then be one of the two:

        * the record carried through the note -- ``counted``: the kill came
          after Aegis persisted it (or a resolve interrupted after its own note);
        * the record itself -- ``missed``: the kill came before it.

        Nothing else moves those two fields between that save and this resolve:
        only the note and ``resume`` write them, ``resume`` refuses while this
        dispute stands, and a halted campaign decides no minute. So neither the
        log's last restated hash (which a RESUME, an OPERATOR or an incomplete
        minute does not restate) nor any other Aegis field enters the proof, and
        a resolve killed before its ledger save is judged again, from the same
        record, by the next one.
        """
        if PositionSide(side) not in (PositionSide.LONG, PositionSide.SHORT):
            return "unmoved"  # a settlement on no position is never noted
        before = self.position.ledger.state.aegis_funding_before
        if before is None or before["instant_ns"] != int(instant_ns):
            return None
        prior = (before["funding_adverse_streak"], before["funding_halt"])
        # A detached engine -- no state file, no switch -- so the replay
        # persists nothing anywhere and needs no clock.
        replay = RiskEngine(
            self.risk.limits,
            clock=no_authoritative_time,
            check_kill_switch_at_construction=False,
        )
        replay.state = RiskState.from_dict(
            {
                **self.risk.snapshot(),
                "funding_adverse_streak": prior[0],
                "funding_halt": prior[1],
            }
        )
        replay.note_funding_settlement(
            self.position.config.perp_symbol, PositionSide(side), float(Decimal(str(rate)))
        )
        after = (replay.state.funding_adverse_streak, replay.state.funding_halt)
        live = (self.risk.state.funding_adverse_streak, self.risk.state.funding_halt)
        if live not in (prior, after):
            return None
        if after == prior:
            return "unmoved"
        return "counted" if live == after else "missed"

    def resolve_risk_state(self, note: str) -> TickOutcome:
        """`resolve --risk-state`: R1-c's continuity dispute. Refuses what it cannot.

        R1-c seals Aegis when ``risk.json`` is absent, unreadable, pre-schema, or
        not the state the decision log last restated -- and a crash window the
        runner can PROVE is deferred at start, never sealed, so what reaches
        this command is a file no proof connects to the log. The log restates
        the risk state only as a hash, so the state it last described cannot be
        rebuilt from it, and adopting the file as found would be adopting a
        state nothing vouches for. The one way out is to restore the
        campaign's own ``risk.json`` (a copy the log's last ``risk.state_hash``
        matches); the next start then finds no dispute. This command says so,
        names what is unknowable, and changes nothing.
        """
        note = (note or "").strip()
        if not note:
            raise RunnerError("resolve requires an operator note stating what was checked")
        self._require_active("resolve --risk-state")
        verdict = self._risk_continuity
        if not self.risk.continuity_disputed or verdict.fault is None:
            raise RunnerError(
                "Aegis is not sealed by an R1-c continuity dispute: there is nothing for "
                "`resolve --risk-state` to resolve. Nothing has been changed."
            )
        raise RunnerError(
            f"cannot resolve {verdict.fault.value}: the risk state the decision log last "
            "described -- its peak, its day baseline, its streaks, its disputes and its "
            "halt -- is recorded there only as a hash, so it cannot be rebuilt, and the "
            "file as found is not provably this campaign's. Restore the campaign's own "
            "risk.json (one whose hash is the log's last risk.state_hash) and start "
            "again. Nothing has been changed."
        )

    def resolve_emergency(self, note: str) -> TickOutcome:
        """`resolve --emergency`: acknowledge a recorded persistence failure.

        The trace has already been copied into the decision log by the start
        that found it (`RecoveryCause.PERSISTENCE_FAILURE`), and it is copied
        again into this command's own records, so nothing is lost when the
        reserve is re-armed. Re-arming is the only write here besides the two
        records. It does not resume: the halt stays until `resume`, after the
        operator has checked what the failure left behind.
        """
        note = (note or "").strip()
        if not note:
            raise RunnerError("resolve requires an operator note stating what was checked")
        self._require_active("resolve --emergency")
        trace = self._emergency
        if not trace.needs_attention:
            raise RunnerError(
                f"the emergency record holds no failure (it is {trace.state.value}). "
                "Nothing has been changed."
            )
        self._require_recordable("resolve --emergency")
        details = {
            "selector": "emergency",
            "emergency_state": trace.state.value,
            "emergency_digest": trace.digest or None,
            "emergency_slots": [dict(slot) for slot in trace.slots],
        }
        seq = self._operator_requested("resolve-emergency", note, details)
        try:
            emergency.rearm(self.state_dir)
        except OSError as exc:
            raise PersistenceFailure(
                emergency.EMERGENCY_NAME, "rearm", errno_name(exc)
            ) from exc
        self._emergency = emergency.read_trace(self.state_dir)
        record_hash = self._operator_completed(
            "resolve-emergency", note, seq, {"selector": "emergency", "rearmed": True}
        )
        return self._outcome(record_hash)

    def resolve_equity(self, note: str) -> TickOutcome:
        """`resolve --equity`: settle the equity dispute a restart raised.

        R1-b makes a restart reconcile the persisted risk equity against the
        carry ledger and HALT when they disagree. That halt's cause is re-read at
        every construction, so `resume` -- which clears the flag and does not
        touch either equity -- would be undone by the very next process; this is
        that dispute kind's one clearing path.

        **What it decides.** That the campaign's ACCOUNTING is the reading to
        keep, and that Aegis's copy of it was stale. The number adopted is read
        through :func:`chimera.demo.risk_wiring.ledger_equity`, the same function
        the reconciliation compares against, so the dispute cannot re-raise
        itself. The opposite direction -- rewriting the ledger -- is not offered:
        it would be an accounting record no accounting produced.

        **What it refuses.** Everything that is not this dispute: an unhalted
        Aegis, a halt on anything else (checked again by
        :meth:`chimera.risk.RiskEngine.adopt_reconciled_equity`), a continuity
        seal, a ledger that may not speak.

        **R1-i.** The ``requested`` record precedes the adoption. The old order
        -- adopt and persist, then append -- left a window in which `risk.json`
        was running while the log's last statement about it was the start's
        HALT, which R1-c seals as a halt cleared behind the log's back.

        If the adopted equity is itself a breach, Aegis halts on that instead,
        named; the two files agree either way. Idempotent: once settled there is
        no dispute left, so a second invocation refuses and changes nothing.
        """
        note = (note or "").strip()
        if not note:
            raise RunnerError(
                "resolve-equity requires an operator note stating what was checked and "
                "why the campaign's accounting is the reading to keep"
            )
        self._require_active("resolve-equity")
        reason = self.risk.state.halt_reason
        if self.risk.continuity_disputed:
            raise RunnerError(
                "cannot settle the equity dispute: Aegis is sealed by an R1-c continuity "
                f"dispute and is halted on {reason!r}. The persisted risk state is not "
                "known to be this campaign's, so no equity adopted into it could be "
                "written; nothing was changed. See the RECOVERY record and "
                "docs/demo_runbook.md"
            )
        if not self.risk.state.halted or not is_equity_reconciliation_halt(reason):
            held = f"halted on {reason!r}" if self.risk.state.halted else "not halted"
            raise RunnerError(
                f"there is no equity dispute to settle: Aegis is {held}. This command "
                "settles only the halt a restart raises when the persisted risk state "
                "and the carry ledger state different equities, or when the ledger "
                "could not be read at all"
            )
        self._require_recordable("resolve-equity")
        if not self._ledger_may_speak():
            raise RunnerError(
                f"cannot settle the equity dispute: {self._ledger_state_complaint()}. "
                "The accounting is what this command adopts, so it cannot run until the "
                "ledger speaks for this campaign again -- restore it from a copy at "
                "least as recent as the log's last ledger_effect and FUNDING records, "
                "then start again. Settling from the placeholder would write a number "
                "no file holds into Aegis."
            )
        accounted = ledger_equity(self.state_dir, capital=self.capital)
        if accounted is None:
            raise RunnerError(
                "cannot settle the equity dispute: the carry ledger could not be read"
            )
        before = self.risk.state.equity
        seq = self._operator_requested(
            "resolve-equity",
            note,
            {
                "settling": reason,
                "risk_equity_before": repr(before),
                "adopted_equity": str(accounted),
            },
        )
        self.risk.adopt_reconciled_equity(float(accounted), clearing=reason, note=note)
        record_hash = self._append(
            RecordKind.OPERATOR,
            self._minute_ns(),
            {
                "operator": {
                    "command": "resolve-equity",
                    "note": note,
                    "phase": "completed",
                    "request_seq": seq,
                    "settled": reason,
                    "risk_equity_before": repr(before),
                    "adopted_equity": str(accounted),
                    "halted_after": self.risk.state.halt_reason,
                },
                "position_after": self._position_block(),
            },
        )
        self.save_state()
        # Bookkeeping, not a second decision: this runner's HALT came from Aegis
        # and Aegis has just answered.
        if self.risk.state.halted:
            self._enter(RunnerState.HALT)
            self.halt_reason = self.risk.state.halt_reason
        else:
            self.halt_reason = None
            self._enter(RunnerState.READY)
        return self._outcome(record_hash)

    def shutdown(self, note: str = "") -> TickOutcome:
        """Finish, persist, write SHUTDOWN, and stop. Never mid-record."""
        self._require_active("shutdown")
        self._enter(RunnerState.SHUTDOWN)
        self._save_ledger()
        record_hash = self._append(
            RecordKind.SHUTDOWN, self._minute_ns(), {"operator": {"note": note}}
        )
        self.save_state()
        if self._log is not None:
            log, self._log = self._log, None
            try:
                log.close()
            except OSError as exc:
                # R1-i: the final fsync of the day file is a persistence step too.
                raise PersistenceFailure(LOG_DIR_NAME, "close", errno_name(exc)) from exc
        # Last, and after the log is closed: `chimera_demo_up` says the process
        # stopped on purpose, which is what tells a clean shutdown apart from the
        # scrape failure of a process that died mid-record.
        self.telemetry.on_shutdown()
        return TickOutcome(
            self.cursor.last_minute_processed or 0,
            self.state,
            RecordKind.SHUTDOWN,
            record_hash=record_hash,
        )

    # ------------------------------------------------------------------
    # driving
    # ------------------------------------------------------------------
    def run_minutes(self, minutes: Iterable[int]) -> list[TickOutcome]:
        """Process the given minutes in order, stopping at HALT or at a deferral.

        A deferred minute (R1-g) ends the run exactly as a halt does: the minutes
        after it may not be decided ahead of it, and a replay that stepped past
        it would log them in an order no live run can produce.
        """
        self._require_active("run_minutes")
        outcomes = []
        for minute in minutes:
            if self.state in (RunnerState.HALT, RunnerState.FEED_STALLED):
                break
            outcome = self.tick(minute)
            outcomes.append(outcome)
            if outcome.kind is None:
                break
        return outcomes

    def replay(self, start_ms: int, end_ms: int) -> list[TickOutcome]:
        """Section 12.3's `replay(from, to)`. Inclusive of both ends."""
        minutes = list(range(int(start_ms), int(end_ms) + 1, 60_000))
        return self.run_minutes(minutes)

    def catch_up(
        self, *, now_ms: int | None = None, stop: Callable[[], bool] | None = None
    ) -> list[TickOutcome]:
        """Decide every pending minute, in order, since the last decided one.

        **R1-g retired the age cap.** Section 2.2 line 120 had the runner decide
        only the newest `max_catchup_minutes` (3) pending minutes and write
        `SKIPPED_STALE` for every older one; the master roadmap's R1-g replaces
        that with "the runner decides every closed minute since its last decided
        minute (no three-minute cap)", accepted on zero `SKIPPED_STALE` minutes
        while the recorder is healthy. This build writes no `SKIPPED_STALE` at
        all; the kind stays readable because logs written before it hold them.

        Deciding an old minute is sound here because nothing about it is read
        from the present: its inputs are its own recorded row, its fills are
        priced off the book recorded in it, and `RunnerClock` moves only to its
        close. A minute decided late is decided exactly as it would have been on
        time -- which is also why a replay reproduces it. Whether the feed is
        live enough to be trading at all is the READY gate's question (R1-f).

        Nothing is written for a catch-up that is not written on time: no
        `catch_up` flag, no age. In a replay every minute is caught up, so such a
        field would record when the runner looked, not what it decided.

        A minute that is not decidable yet (R1-g's funding deferral, or a day
        caught mid-rewrite) ends the pass with the cursor on the minute before
        it; the service comes round again at its next wake.

        `now_ms` is the instant catching up is happening at. Without one the
        newest minute the feed holds is used, because that is the newest minute
        that could be decided; a caller that means something else says so.

        `stop` is R1-d's shutdown request, asked only BETWEEN minutes. A tick is
        never interrupted -- its PERSISTENCE always completes -- so a service
        told to stop in the middle of a long catch-up finishes the minute in
        hand and leaves the rest for the next start, instead of making the
        supervisor wait out the whole backlog -- which, without a cap, may be
        every minute since an outage began.
        """
        self._require_active("catch_up")
        # Read once. The window is what it was when catching up began; letting it
        # move as minutes are processed would make the answer depend on how long
        # the catch-up itself took, which is a wall-clock dependency by another
        # name and would not replay.
        try:
            newest = self._newest_minute_ms(now_ms=now_ms)
        except FeedNotReady:
            return []
        if newest is None:
            # No minute exists to catch up TO. The cursor's `next_minute_ms`
            # answers "cursor + one minute" for ever whether or not a file holds
            # it, so without this the loop below walks forward without end
            # writing INCOMPLETE_STATE records for minutes no recorder ever
            # wrote -- fabricated evidence, and an unbounded log.
            return []
        outcomes: list[TickOutcome] = []
        while True:
            if self.state in (RunnerState.HALT, RunnerState.FEED_STALLED) or (
                stop is not None and stop()
            ):
                break
            # Bounded by `newest`, never by `now_ms` alone: with no `now_ms` the
            # cursor's own `next_minute_ms` hands back cursor + one minute for
            # ever, whether or not a file holds it, so the loop's end has to be
            # the newest minute that EXISTS.
            try:
                minute = self.cursor.next_minute_ms(now_ms=newest)
            except FeedNotReady:
                break
            if minute is None:
                break
            outcome = self.tick(minute)
            outcomes.append(outcome)
            if outcome.kind is None:
                break  # deferred: nothing after it may be decided first
        return outcomes

    def _newest_minute_ms(self, *, now_ms: int | None = None) -> int | None:
        """The newest minute catching up could decide.

        `now_ms` when the caller named one, and otherwise the newest minute the
        feed actually holds. Read from the files rather than from a clock: the
        runner reads no clock, and a replay of the same files has to find the
        same answer.
        """
        if now_ms is not None:
            return int(now_ms)
        return self.cursor.latest_minute_ms()

    def _deferred(self, minute_ms: int, reason: str) -> TickOutcome:
        """R1-g: the minute waits. Nothing is written and the cursor does not move.

        No record, deliberately. A deferral is the absence of an outcome yet,
        and writing it would put into the campaign log an event that depends on
        when the runner looked -- a replay over the finished files defers
        nothing, so its log would differ. The next pass meets the same minute.
        """
        logger.warning("minute %s deferred: %s", minute_ms, reason)
        return TickOutcome(minute_ms, self.state, None, detail=reason)

    def _deferral_safety(self, minute_ms: int, pending_ms: int) -> TickOutcome | None:
        """R1-g: what a funding deferral may not suspend. Returns an outcome when
        it stopped the runner.

        A deferred minute holds the ORDINARY decisions -- it and every minute
        after it stay undecided, the cursor and the clock stay where they are,
        no rule runs, nothing is booked and nothing is ordered -- but not the
        safety of the position already held. While the minute waits the feed
        runs on, and the independent review of PR #108 (finding F2) showed a
        runner that stayed READY for hours ignoring its kill switch and a touch
        on the newer marks. So on every pass that meets the deferral:

        1. the kill switch, as `_safety_checks` checks it;
        2. section 6.7's touch, on every minute the recorder has published from
           the deferred one to its newest. Asked with `equity_at`, which marks
           nothing: marking a later minute's ledger and then deciding an
           earlier one would carry the later low into the earlier records. A
           touch is then taken by `_liquidation_check`, exactly as a tick takes
           it -- Aegis halted, LIQUIDATION_TOUCH, flatten, HALT -- stamped on
           the last decided minute as R1-f's stall tick stamps it, so restart
           triage reads it as a decided minute's tail and never moves the cursor
           past the deferred minute. The equity leaves out the unresolved
           settlement, which cannot be known yet. A minute without a complete
           row is passed over, as a tick passes it over;
        3. the bound. Once the recorder has published market data more than
           `max_data_delay_s` past the instant and still not its settlement row,
           the funding feed is stale by the campaign's own data-delay limit,
           and the runner halts ``funding_unresolved_timeout`` with the position
           held. The age is read off the recorded files (the newest published
           minute's close against the instant), not off a timer, so a restart
           neither resets it nor grants a fresh wait, and a replay of the same
           files halts at the same minute. Only an operator `resume` leaves the
           halt, and a runner resumed before the row lands halts again.

        No funding is booked here: that window would have to pass the instant it
        is waiting on. A feed stall is not declared either: the heartbeat still
        says whether the feed is live (R1-f), and a missing settlement row is not
        a stale kline stream. Repeated passes over unchanged files write
        nothing.
        """
        if self.risk.check_kill_switch():
            self._halt("kill_switch")
            return TickOutcome(minute_ms, self.state, RecordKind.HALT, detail="kill_switch")
        try:
            newest = self.cursor.latest_minute_ms()
            touched = self._touch_while_deferred(minute_ms, newest)
        except FeedNotReady:
            return None  # a day mid-rewrite: the next pass reads it
        except Exception as exc:
            reason = f"feed_unreadable: {exc}"
            self._halt(reason)
            return TickOutcome(minute_ms, self.state, RecordKind.HALT, detail=reason)
        instant = iso_minute(int(pending_ms) * _MS_TO_NS)
        if touched is not None:
            held = self._minute_ns() // _MS_TO_NS
            # The observed minute's book, so the flatten fills where that
            # minute's tick would have.
            self.position.install_quote(touched)
            return self._liquidation_check(
                held,
                touched,
                context=(
                    f"; on the recorded minute {touched.minute} while the funding "
                    f"instant {instant} was unresolved and the minute "
                    f"{iso_minute(held * _MS_TO_NS)} the last decided"
                ),
            )
        limit_s = float(self.risk.limits.max_data_delay_s)
        overdue_s = (
            (newest if newest is not None else minute_ms) + 60_000 - pending_ms
        ) / 1000
        if overdue_s > limit_s:
            reason = (
                f"funding_unresolved_timeout: the settlement row for the funding instant "
                f"{instant} was not recorded within max_data_delay_s ({limit_s:g} s) of "
                "it; the position is held and no later minute is decided"
            )
            logger.critical(
                "the recorder has published %.0f s past the funding instant %s without "
                "its settlement row",
                overdue_s,
                instant,
            )
            self._halt(reason)
            return TickOutcome(minute_ms, self.state, RecordKind.HALT, detail=reason)
        return None

    def _touch_while_deferred(
        self, first_ms: int, newest_ms: int | None
    ) -> MarketState | None:
        """The first published minute from ``first_ms`` whose row touches (6.7)."""
        if newest_ms is None or self._position_is_flat():
            return None
        for minute in range(int(first_ms), int(newest_ms) + 60_000, 60_000):
            state = self.cursor.state_for(minute, now_ns=self.clock.now_ns)
            if not state.complete:
                continue
            try:
                equity = self.position.equity_at(state)
                if self.position.liquidation_touched(state, equity=equity):
                    return state
            except Exception:
                return state  # unknown on a non-flat position: `_liquidation_check` refuses it
        return None

    # ------------------------------------------------------------------
    # R1-f: the READY gate and the stall tick
    # ------------------------------------------------------------------
    def check_feed(self, now_ns: int) -> int | None:
        """Canonical R1-f's READY gate: is the feed fresh enough to catch up?

        ``now_ns`` is the OPERATIONAL clock (R1-e), handed in by the service
        loop; the runner reads no clock of its own. The authority is the
        recorder's heartbeat (the roadmap's "or as the recorder heartbeat age"),
        not the newest normalized minute. R1-f chose it because the recorder then
        re-rendered the open day every 300 s or slower; R1-g, which publishes
        each minute within seconds of it settling, keeps it, because a minute
        still waits to settle (up to the recorder's cap on a quiet stream) and
        the heartbeat says directly what the newest file only implies. The
        age is ``now_ns`` minus `fresh_through_ns` -- the earlier of the
        heartbeat's own stamp and the required kline stream's last event -- and
        never the decision clock against itself, which is all `tick`'s old
        `note_feed` call ever measured.

        Stale is an age ABOVE `max_data_delay_s`; exactly at it is fresh, the
        comparison `RiskEngine.note_feed` documents. A NEGATIVE age is stale
        too, for `note_feed`'s reason: an instant after the present means the
        clocks disagree and the feed's age is unknown. So is a heartbeat that is
        missing or unreadable, and a required stream that is absent, not up
        (disconnected or halted), or has never delivered an event. The newest
        normalized minute decides nothing here; it is only written into the
        records as a recorded fact.

        Two transitions, and only between READY and FEED_STALLED. From any other
        state -- HALT above all -- this changes nothing, so a fresh feed can
        never clear a halt:

        * READY and stale -> one FEED_STALLED record, then FEED_STALLED;
        * FEED_STALLED and fresh -> one FEED_RESUMED record, then READY.

        ``now_ns`` decides WHETHER a record is written and is never written
        itself, and neither is anything read from the heartbeat: both records
        carry the newest minute and the configured limit, which are recorded
        facts, and their minute and ``runner_now_ns`` are the decision clock's as
        always. Aegis is not told. A stale feed is not a risk halt, and nothing
        is set that an operator would have to clear.

        Returns the operational instant after which the feed turns stale if the
        heartbeat does not advance, or None when the heartbeat vouches for
        nothing. The service wakes then, so a dead feed is caught within the
        limit plus the READY grace whatever the limit is.
        """
        self._require_active("check_feed")
        limit_s = float(self.risk.limits.max_data_delay_s)
        limit_ns = int(round(limit_s * 1e9))
        try:
            heartbeat = read_heartbeat(self.root)
        except RecorderHealthError as exc:
            logger.warning(
                "the recorder heartbeat is unreadable, so the feed is stale: %s", exc
            )
            heartbeat = None
        through = fresh_through_ns(heartbeat)
        stale_after = None if through is None else through + limit_ns
        if self.state not in (RunnerState.READY, RunnerState.FEED_STALLED):
            return stale_after
        age_ns = None if through is None else int(now_ns) - through
        stale = age_ns is None or age_ns < 0 or age_ns > limit_ns
        stalling = stale and self.state is RunnerState.READY
        resuming = not stale and self.state is RunnerState.FEED_STALLED
        if stalling or resuming:
            try:
                newest = self.cursor.latest_minute_ms()
            except FeedNotReady:
                # A day mid-rewrite (R1-g): the transition waits for the next
                # pass rather than record a newest minute it could not read.
                return stale_after
        if stalling:
            self._append(
                RecordKind.FEED_STALLED,
                self._minute_ns(),
                self._feed_payload(newest, limit_s, stalled=True),
            )
            self.save_state()
            self._enter(RunnerState.FEED_STALLED)
            logger.warning(
                "FEED_STALLED: the recorder heartbeat vouches for the feed up to %s s "
                "ago (None: not at all), limit %.0f s; positions are held and the "
                "stall tick runs",
                None if age_ns is None else f"{age_ns / 1e9:.1f}",
                limit_s,
            )
        elif resuming:
            self._append(
                RecordKind.FEED_RESUMED,
                self._minute_ns(),
                self._feed_payload(newest, limit_s, stalled=False),
            )
            self.save_state()
            self._enter(RunnerState.READY)
            logger.warning("FEED_RESUMED: the recorder heartbeat vouches for a fresh feed")
        return stale_after

    def _feed_payload(
        self, newest: int | None, limit_s: float, *, stalled: bool
    ) -> dict[str, Any]:
        """A FEED_STALLED or FEED_RESUMED record's body: recorded facts only."""
        return {
            "feed": {
                "newest_minute": (
                    None if newest is None else iso_minute(int(newest) * _MS_TO_NS)
                ),
                "max_data_delay_s": limit_s,
            },
            # What is held through the stall: the position is not touched.
            "position_after": self._position_block(),
            "veto_or_rejection": (
                {
                    "stage": "feed",
                    "label": "feed_stalled",
                    "detail": (
                        "the recorder heartbeat does not vouch for the um.kline_1m "
                        f"stream within max_data_delay_s ({limit_s:g} s) of the "
                        "operational clock: the heartbeat or the stream's last event "
                        "is older than that or lies ahead of the clock, or the "
                        "heartbeat is missing or the stream is not up. Nothing is "
                        "decided until it does; the position is held, and the kill "
                        "switch, funding and liquidation are still checked on the "
                        "last processed minute. newest_minute is the newest "
                        "normalized minute, recorded as a fact, not the authority"
                    ),
                }
                if stalled
                else None
            ),
        }

    def stall_tick(self) -> TickOutcome | None:
        """R1-f's stall tick: keep a held position safe while the feed is stale.

        The service calls it on each wake while FEED_STALLED, on the operational
        clock's schedule, in place of `catch_up`. It runs `_safety_checks` -- the
        kill switch, section 6.5's funding and section 6.7's liquidation check,
        the tick's own -- against the LAST processed minute, read again from the
        recorder's files, so a restart mid-stall checks the same minute.

        What it does not do, by construction: observe the decision clock (so
        `RunnerClock` stays where the last minute left it), evaluate a rule, plan
        an order, mark a minute processed, or read anything newer than that
        minute. Funding is `_settle_funding`'s window ``open < settlement <=
        close``, with the close of that last minute, so only a settlement row
        that arrived late for an instant already passed can be booked, once --
        never one the feed has not reached. A liquidation touch is a real touch
        on the last recorded mark, and flattens and halts as it would in a tick;
        a stale feed alone flattens nothing. Repeated calls on unchanged files
        write nothing.
        """
        self._require_active("stall_tick")
        if self.state is not RunnerState.FEED_STALLED:
            raise RunnerError(
                f"stall_tick runs only while FEED_STALLED, not {self.state.value}"
            )
        minute = self.cursor.last_minute_processed
        state = None
        if minute is not None:
            try:
                state = self.cursor.state_for(minute, now_ns=self.clock.now_ns)
            except FeedNotReady:
                return None  # a day mid-rewrite (R1-g): the next stall tick reads it
            except Exception as exc:
                reason = f"feed_unreadable: {exc}"
                self._halt(reason)
                return TickOutcome(minute, self.state, RecordKind.HALT, detail=reason)
            # The minute the stall holds on, not a minute attempted: seeds the
            # age gauges in a process restarted into a stall, which has read none.
            self.telemetry.on_minute(
                minute_ns=int(minute) * _MS_TO_NS, missing=state.missing, attempted=False
            )
        if state is None or not state.complete:
            # Nothing recorded to check a position against. The switch still is.
            if self.risk.check_kill_switch():
                self._halt("kill_switch")
                return TickOutcome(
                    minute or 0, self.state, RecordKind.HALT, detail="kill_switch"
                )
            return None
        assert minute is not None
        # The same book the minute was decided on, so an emergency reduce after a
        # touch fills where a tick's would -- including in a fresh process.
        self.position.install_quote(state)
        return self._safety_checks(minute, state, stalled=True)

    def _feed_stall_open(self) -> bool:
        """Whether the log's newest stall record opened a stall rather than ended one."""
        from chimera.demo.decision_log import day_files, read_records

        pair = (RecordKind.FEED_STALLED.value, RecordKind.FEED_RESUMED.value)
        for path in reversed(day_files(self.state_dir / LOG_DIR_NAME)):
            last = None
            for record in read_records(path):
                if record.get("kind") in pair:
                    last = record["kind"]
            if last is not None:
                return last == RecordKind.FEED_STALLED.value
        return False

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    def _minute_ns(self) -> int:
        last = self.cursor.last_minute_processed
        if last is not None:
            return int(last) * _MS_TO_NS
        first = self.cursor.next_minute_ms()
        if first is not None:
            return int(first) * _MS_TO_NS
        # A record still needs a minute. Use the clock's own minute floor rather
        # than inventing one: iso_minute refuses a non-boundary instant.
        return (self.clock.now_ns // MINUTE_NS) * MINUTE_NS

    def _corrected_this_minute(self, minute_ns: int) -> bool:
        """Whether a section 6.3 correction flatten already ran in this minute."""
        if not self._position_is_flat():
            return False
        stamp = datetime.fromtimestamp(
            (int(minute_ns) + MINUTE_NS) / 1_000_000_000, tz=timezone.utc
        ).isoformat()
        for executor in (self.position.spot, self.position.perp):
            reasons = executor.store.state.flatten_reasons
            if (
                reasons
                and reasons[-1].get("reason") == FlattenCause.HEDGE_CORRECTION.value
                and reasons[-1].get("at") == stamp
            ):
                return True
        return False

    def _position_is_flat(self) -> bool:
        """Whether both legs are flat, read from the stores (R1-i)."""
        return (
            self.position.leg(SPOT_LEG).quantity == ZERO
            and self.position.leg(PERP_LEG).quantity == ZERO
        )

    def _portfolio(self, state: MarketState) -> dict[str, Any]:
        """The read-only view a rule is given. Never the position object itself."""
        ledger = self.position.ledger.state
        equity = ledger.last_equity if ledger.last_equity is not None else self.capital
        return {
            "equity": str(equity),
            "hedge_state": self.position.state.value,
            "spot_qty": str(self.position.leg("spot").quantity),
            "perp_qty": str(self.position.leg("perp").quantity),
            "imbalance": str(self.position.imbalance()),
        }

    def _position_block(self) -> dict[str, str]:
        return {
            "hedge_state": self.position.state.value,
            "spot_qty": str(self.position.leg("spot").quantity),
            "perp_qty": str(self.position.leg("perp").quantity),
            "imbalance": str(self.position.imbalance()),
        }

    def _decision_payload(
        self,
        state: MarketState,
        decisions: Sequence[RuleDecision],
        intents: Sequence[Any],
        veto: Mapping[str, Any] | None,
        outcome: Any,
        mark: Any,
        orders_before: Mapping[str, frozenset[str]],
    ) -> dict[str, Any]:
        actionable = [d for d in decisions if d.is_actionable]
        primary = actionable[0] if actionable else (decisions[0] if decisions else None)
        payload: dict[str, Any] = {
            "inputs": {
                "contract_hash": _prefixed(getattr(self.contract, "contract_hash", "")),
                "um_minute_digest": state.perp_digest,
                "spot_minute_digest": state.spot_digest,
                "book_um": _plain(state.book_perp),
                "book_spot": _plain(state.book_spot),
                "mark": str(state.mark) if state.mark is not None else None,
                "funding_last": (
                    str(state.funding_rate_last)
                    if state.funding_rate_last is not None
                    else None
                ),
                # R1-k: the rate in effect that Aegis's funding-cost entry veto
                # judged this minute, beside the realised `funding_last` it is not.
                "funding_current": (
                    str(state.funding_rate_current)
                    if state.funding_rate_current is not None
                    else None
                ),
                "inputs_hash": _inputs_hash(state),
            },
            "requested_action": [
                {
                    "leg": intent.leg,
                    "purpose": getattr(intent, "purpose", ""),
                    "side": getattr(intent.side, "value", str(intent.side)),
                    "qty": str(intent.quantity),
                }
                for intent in intents
            ],
            "risk": {
                **_risk_statement(self.risk),
                "decisions": [] if veto is None else [dict(veto)],
            },
            "execution": _execution_block(self.position, orders_before),
            "position_after": self._position_block(),
            "ledger_effect": self._ledger_effect(mark.equity),
            "veto_or_rejection": dict(veto) if veto else None,
            "shadow": [
                {"rule_id": d.rule_id, "reason": d.reason, **d.to_record()["signal"]}
                for d in decisions
                if not d.is_actionable
            ],
        }
        if primary is not None:
            payload.update(primary.to_record())
        return payload


# ----------------------------------------------------------------------
# small pure helpers, kept out of the class so tests can reach them
# ----------------------------------------------------------------------
#: The settlement instant's field name, taken from the feed rather than repeated.
_SETTLEMENT_FIELD = SETTLEMENT_INSTANT_FIELD


def _venue_symbol(contract: Any) -> str:
    """The perpetual market's symbol AS THE VENUE SPELLS IT, from the contract.

    ``BTCUSDT``, not ``BTC/USDT:USDT``. It is read off the contract rather than
    written down here so a campaign on another instrument cannot silently book
    this one's settlements; see :func:`chimera.demo.feed.settlement_from_row` for
    why the two spellings may never be confused.
    """
    try:
        return str(contract.market(PERP_MARKET).symbol)
    except Exception as exc:  # pragma: no cover - a contract without the market
        raise RunnerError(
            f"the campaign's contract does not name a {PERP_MARKET!r} market, so a "
            f"funding settlement cannot be attributed to an instrument: {exc}"
        ) from exc


def _prefixed(value: str) -> str:
    """Render a bare 64-hex digest as section 9.2's ``sha256:<hex>``.

    `RecorderContract.contract_hash` is stored bare; section 9.1 writes it
    prefixed, and `chimera.demo.decision_log` holds every field whose name ends
    in `_hash` to the prefixed form. The prefix is part of the value rather than
    decoration -- a prefixed and an unprefixed digest compare unequal -- so it
    is applied here, at the boundary, rather than by changing what the recorder
    stores.
    """
    if not value:
        return ""
    return value if value.startswith("sha256:") else f"sha256:{value}"


def _plain(mapping: Mapping[str, Any]) -> dict[str, Any]:
    """The feed's coercion, not a second one. See `chimera.demo.feed.plain_json`."""
    return plain_json(dict(mapping))


def _inputs_hash(state: MarketState) -> str:
    from chimera.demo.rules import canonical_hash

    return canonical_hash(state.canonical())


def _equity_mark_time(now_ns: int) -> datetime:
    """Keep Aegis's UTC day from rounding up at the end of the last second."""
    return datetime.fromtimestamp(now_ns // 1_000_000_000, timezone.utc)


def _risk_hash(risk: RiskEngine) -> str:
    """Section 9.1's `risk.state_hash` for the LIVE engine.

    The field list and the hashing are
    `chimera.demo.risk_continuity.risk_state_hash`'s, because canonical R1-c
    computes the same hash for a state it read off disk and never started. Two
    spellings of it would let the record the runner writes and the comparison
    the next start makes drift apart -- which is the one way a continuity check
    can fail silently.
    """
    return risk_state_hash(risk.snapshot())


def _risk_statement(risk: RiskEngine) -> dict[str, str]:
    """The hash half of a record's ``risk`` block, with the policy it was taken
    under (R1-j). The next start's R1-c reads the policy back and hashes the file
    under it, so which fields the hash covers is stated, not implied."""
    return {"state_hash": _risk_hash(risk), "hash_policy": RISK_HASH_POLICY}


#: R1-j: the key a REPLAYED operator record carries, naming the committed action
#: that produced it. The CLI never passes one, so a live record never has it.
REPLAY_ACTION_KEY = "replay_action"


def _attribution(replay_action: Mapping[str, str] | None) -> dict[str, Any]:
    if replay_action is None:
        return {}
    return {
        REPLAY_ACTION_KEY: {
            "id": str(replay_action["id"]),
            "file_hash": str(replay_action["file_hash"]),
        }
    }


def _config_hash(config: DemoConfig) -> str:
    from chimera.demo.config import config_hash

    return config_hash(config)


def _execution_block(
    position: Any, before: Mapping[str, frozenset[str]]
) -> list[dict[str, Any]]:
    """Section 9.1's ``execution`` list: the orders THIS minute produced.

    `HedgeOutcome` carries which legs filled, not the orders that filled them,
    so the order records come from each executor's own store -- the same store
    the executor persisted before this ran, which is what makes the record and
    the store agree by construction rather than by copying.

    ``before`` is the set of order ids each leg held before the minute, so the
    block names only what this minute added. Without it a record would restate
    the whole order history every tick, and the log would grow quadratically.
    """
    block: list[dict[str, Any]] = []
    for leg, executor in (("spot", position.spot), ("perp", position.perp)):
        orders = getattr(getattr(executor, "store", None), "state", None)
        if orders is None:
            continue
        for order_id, record in sorted(orders.orders.items()):
            if order_id in before.get(leg, frozenset()):
                continue
            block.append(
                {
                    "leg": leg,
                    "order_id": order_id,
                    "state": getattr(getattr(record, "state", None), "value", ""),
                    "filled_qty": str(getattr(record, "filled_quantity", "")),
                    "average_price": str(getattr(record, "average_price", "")),
                    "fees": str(getattr(record, "fees", "")),
                    # R1-k: why an order ended where it did -- an Aegis veto's
                    # reason above all, which otherwise lived only in the store.
                    "reason": str(getattr(record, "reason", "") or ""),
                }
            )
    return block


def _order_ids(position: Any) -> dict[str, frozenset[str]]:
    """Each leg's order ids right now, so the next record can name only new ones."""
    snapshot: dict[str, frozenset[str]] = {}
    for leg, executor in (("spot", position.spot), ("perp", position.perp)):
        state = getattr(getattr(executor, "store", None), "state", None)
        snapshot[leg] = frozenset(state.orders) if state is not None else frozenset()
    return snapshot
