"""``CarryLedger``: the persistent cash and attribution record of one carry position.

The executors already persist positions and orders (:mod:`chimera.futures.store`).
This ledger persists what neither leg can know on its own: the capital the
position was opened against, where every unit of it went, and whether the two
legs still tell the same story.

**Fails closed, always.** A ledger that cannot be read, whose schema this build
does not recognise, or whose identity does not reconcile is a ledger that is
*disputed* -- never one that is silently reset. A reset ledger looks exactly
like a position that never traded, and that is the one thing an operator must
never be shown by accident. Every refusal here leaves the file on disk
untouched, because it is the only record of what the process did.

**Funding is never netted.** ``funding_received`` and ``funding_paid`` are kept
apart (section 6.5) and reported apart. A single net number hides the case the
demo exists to observe: a position that received a large amount early and has
been paying since.

**The running identity.** Section 6.5 requires that the price PnL of a hedged
position equals ``Q * (basis_entry - basis_now)``, checked against the two legs'
marked PnL every minute. :meth:`CarryLedger.check_identity` is that check. It
has a tolerance because fees and rounding are real, and any disagreement wider
than the tolerance raises a dispute rather than being absorbed.
"""

from __future__ import annotations

import json
import logging
import os
import stat
from dataclasses import dataclass, field, replace
import re
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Mapping

from chimera.carry.accounting import ZERO, CarryError
from chimera.recorder.events import MAX_CANONICAL_NS, MIN_CANONICAL_NS

logger = logging.getLogger(__name__)

#: The persisted schema. A file that does not declare one of
#: :data:`LEDGER_SCHEMAS_READ` is refused.
#:
#: Version 2 (R1-i) adds ``correction``: when the position became PARTIAL and
#: what it was trying to hold, so section 6.3's correction deadline is a fact on
#: disk rather than a counter in a process a restart forgets. A version 1 file
#: carries no such fact, and its absence is NOT read as "no correction under
#: way" -- that is the direction that would hand a restarted PARTIAL a fresh
#: retry budget. It reads as :data:`CORRECTION_UNKNOWN`: a correction whose
#: start is unknown, and therefore already past its deadline, so a PARTIAL
#: loaded from a version 1 file is flattened at the next complete minute. For
#: a position that is not PARTIAL the marker is dropped the first time the
#: state is settled (every start's `reconstruct()` does it), and means nothing.
#:
#: Version 3 (R1-i remediation) adds ``aegis_funding_before``: Aegis's funding
#: guard (``funding_adverse_streak``, ``funding_halt``) as it stood just before
#: ONE settlement was noted, written before the perpetual executor books that
#: settlement. It is what ``resolve --ledger funding_booking_torn`` compares
#: Aegis with to tell a settlement Aegis counted from one it missed. A version 1
#: or 2 file carries no such fact and reads as ``None``: whether Aegis counted a
#: settlement torn under it is then not provable, and the resolve refuses.
#:
#: Version 4 (P1 #2 remediation) adds ``funding_evidence``: the full inputs of
#: ONE settlement's FUNDING journal record -- its identity, side, quantity,
#: rate, mark, window, booking minute, the minute's input digests and Aegis's
#: funding guard before it -- written in the same save that notes
#: ``aegis_funding_before``, before the executor books. The booking's own save
#: clears the guard but KEEPS this: between that save and the record's append
#: a process death leaves the settlement booked with no record anywhere, and
#: this slot is what lets the next start re-evidence the record from facts it
#: can verify -- the recorder's own row, the minute's own digests, the ledger's
#: own per-side totals -- rather than invent any of them. It is cleared only
#: once the record is verifiably in the log. A version 1, 2 or 3 file carries
#: no such fact and reads as ``None``: a settlement booked under one of those
#: whose record is missing is not re-evidenceable, and is refused rather than
#: fabricated.
LEDGER_SCHEMA = "chimera.carry-ledger/4"
LEDGER_SCHEMAS_READ: tuple[str, ...] = (
    LEDGER_SCHEMA,
    "chimera.carry-ledger/3",
    "chimera.carry-ledger/2",
    "chimera.carry-ledger/1",
)

#: ``correction.started_ns`` of a correction whose start is not known: the
#: epoch, so every deadline measured from it has passed.
CORRECTION_UNKNOWN_START = 0

#: How far the running basis identity may disagree with the legs' marked PnL
#: before the position is disputed, in quote currency. Fees and step rounding
#: are real, so the check cannot demand exact equality; a tolerance this tight
#: still catches a leg that is wrong by a fill.
IDENTITY_TOLERANCE = Decimal("0.01")

_MINUTE_NS = 60_000_000_000


class LedgerError(CarryError):
    """The ledger cannot be read, written, or reconciled."""


class LoadOutcome(str, Enum):
    """How :meth:`CarryLedger.open` found the file. Never inferred later."""

    MISSING = "MISSING"
    LOADED = "LOADED"
    UNREADABLE = "UNREADABLE"


def _an_ancestor_is_not_a_directory(path: Path) -> bool:
    """Is ``path`` blocked by an ancestor that exists and is not a directory?

    Answers the question the platform did not, for the case where a missing path
    COMPONENT was reported as a plain "not found". An ancestor that simply does
    not exist yet is not a blockage; an ancestor that exists and is not a
    directory is a filesystem that has stopped making sense, and the ledger fails
    closed onto UNREADABLE rather than claiming the campaign never traded.

    Any error examining an ancestor is itself unexaminable, so it counts as
    blocked: this never turns an unknown into a confident "no".

    :meth:`chimera.risk.RiskEngine._an_ancestor_is_not_a_directory` answers the
    same question for the risk state file. It is restated here rather than
    imported because the import would make `chimera.carry.ledger` -- the
    accounting -- depend on Aegis, and the repository has no module both may
    depend on instead. The two are a dozen lines of pure predicate with no state
    between them; a shared home for them is worth making the day a third caller
    needs one.
    """
    for ancestor in path.parents:
        try:
            mode = ancestor.stat().st_mode
        except FileNotFoundError:
            continue  # not created yet; keep looking for one that is
        except OSError:
            return True  # cannot even examine it
        return not stat.S_ISDIR(mode)
    return False


def _decimal(value: Any, where: str) -> Decimal:
    if isinstance(value, Decimal):
        return value
    try:
        return Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError) as exc:
        raise LedgerError(f"{where} is not a decimal: {value!r}") from exc


def _optional_decimal(value: Any, where: str) -> Decimal | None:
    return None if value is None else _decimal(value, where)


def _text(value: Decimal | None) -> str | None:
    return None if value is None else str(value)


def _spot_principal(data: Mapping[str, Any]) -> Decimal:
    """The persisted spot principal, or what a file without one had booked.

    Before this field existed the only spot principal the ledger could hold was
    ``quantity * spot_entry`` -- ``book_entry`` debited exactly that and
    ``book_reduction`` credited exactly a share of it. So the fallback restates
    the old file rather than guessing at it, and a ledger written by either
    build reloads with the same cash meaning under the same schema id.
    """
    raw = data.get("spot_principal")
    if raw is not None:
        return _decimal(raw, "spot_principal")
    quantity = _decimal(data.get("quantity", "0"), "quantity")
    entry = _optional_decimal(data.get("spot_entry"), "spot_entry")
    return ZERO if entry is None else quantity * entry


@dataclass
class LegAccrual:
    """One leg's cost and realisation accumulators, reported per leg (section 6.5)."""

    fees: Decimal = ZERO
    slippage: Decimal = ZERO
    realised: Decimal = ZERO

    def to_dict(self) -> dict[str, Any]:
        return {
            "fees": str(self.fees),
            "slippage": str(self.slippage),
            "realised": str(self.realised),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], where: str) -> "LegAccrual":
        return cls(
            fees=_decimal(data.get("fees", "0"), f"{where}.fees"),
            slippage=_decimal(data.get("slippage", "0"), f"{where}.slippage"),
            realised=_decimal(data.get("realised", "0"), f"{where}.realised"),
        )


@dataclass
class CarryLedgerState:
    """Everything the ledger persists. Decision-relevant fields only."""

    capital: Decimal
    free_cash: Decimal
    spot: LegAccrual = field(default_factory=LegAccrual)
    perp: LegAccrual = field(default_factory=LegAccrual)
    funding_received: Decimal = ZERO
    funding_paid: Decimal = ZERO
    rebalance_cost: Decimal = ZERO
    quantity: Decimal = ZERO
    spot_entry: Decimal | None = None
    perp_entry: Decimal | None = None
    #: What the spot inventory now held COST, in quote currency, and the
    #: counterpart of :attr:`perp_margin` on the other leg. Both are LEVELS:
    #: :meth:`CarryLedger.book_position` moves ``free_cash`` by the change in
    #: them, so an entry, an increase, a partial reduction and a close are one
    #: piece of arithmetic rather than three.
    #:
    #: It is persisted rather than derived from ``quantity * spot_entry``
    #: because ``quantity`` is the HEDGED quantity -- ``min(spot, perp)`` -- and
    #: the spot leg can hold more than that while a correction is outstanding.
    #: Deriving it would then value the inventory at a quantity the spot leg
    #: does not hold. Additive: :meth:`from_dict` falls back to
    #: ``quantity * spot_entry``, which is exactly what a file written before
    #: this field existed had booked, so the fallback is a restatement and not
    #: a guess.
    spot_principal: Decimal = ZERO
    perp_margin: Decimal = ZERO
    entry_basis: Decimal | None = None
    current_basis: Decimal | None = None
    last_equity: Decimal | None = None
    worst_equity: Decimal | None = None
    #: Settlement instants already booked. The dedup key, persisted so a restart
    #: cannot re-book a settlement the previous process already applied.
    settled: list[int] = field(default_factory=list)
    #: When the position now held was opened, in integer ns. Section 6.9's
    #: funding window is ``open_instant < settlement <= now``, so the lower bound
    #: is a fact about THIS position and has to outlive the process that opened
    #: it; a restart that forgot it would either re-charge settlements from
    #: before the open or, defaulting the other way, charge none at all.
    #:
    #: ``None`` means one of two things and they are deliberately not
    #: distinguished here: the position is flat, or the ledger was written by a
    #: build that did not record the instant. Both are answered the same way by
    #: the caller -- a non-flat position with no open instant has an unknowable
    #: funding window and is refused rather than guessed at. This field is
    #: additive: :meth:`from_dict` reads it with a ``None`` default, so a file
    #: written before it existed still loads under the same schema id, and the
    #: absence means exactly what it says.
    open_instant_ns: int | None = None
    #: Funding instants this position was held across whose settlement row the
    #: runner had not seen yet (R1-g, independent re-review of PR #108, N2). Each
    #: entry says exactly: "the scheduled instant ``instant_ns`` was crossed while
    #: the perpetual leg held ``perp`` (a
    #: :meth:`chimera.futures.domain.Position.to_dict`), opened at
    #: ``open_instant_ns``; no settlement for it has been booked". It claims no
    #: rate, no mark and no amount -- those come only from the row.
    #:
    #: Kept here, beside ``settled`` and ``open_instant_ns``, because a safety
    #: flatten clears the window and zeroes the leg before the row can exist, and
    #: both were the only record of what the settlement is owed on.
    #: :meth:`book_funding` drops the entry in the same save that books its
    #: settlement; an ordinary tick drops it unbooked (:meth:`release_owed`) when
    #: its leg is still held and the ordinary path can answer the row (N2R-1).
    #: A liquidation touch adds ``held_until_ns`` (:meth:`end_owed`): the close of
    #: the minute that touched, after which the recorded leg was not held, so the
    #: entry answers no row stamped later (RR-1). Additive, like
    #: ``open_instant_ns``: absent reads as none.
    funding_owed: list[dict[str, Any]] = field(default_factory=list)
    #: The most recent identity residual, kept so a report can show how close the
    #: position runs to its tolerance rather than only whether it broke it.
    identity_gap: Decimal | None = None
    #: Section 6.3's correction, while the position is PARTIAL (R1-i): the
    #: instant (ns) the imbalance was first observed and the quantity the
    #: position was trying to hold (``None``: reduce the larger leg to the
    #: smaller). ``None`` whenever the position is not PARTIAL.
    correction: dict[str, Any] | None = None
    #: Aegis's funding guard just before a settlement is noted (version 3):
    #: ``{"instant_ns", "funding_adverse_streak", "funding_halt"}``, saved before
    #: the perpetual executor books the settlement at ``instant_ns`` and cleared
    #: by :meth:`CarryLedger.book_funding` in the save that books it. So while a
    #: booking is torn -- the executor has it, this ledger does not -- the file
    #: still holds the guard as it was before that exact settlement.
    aegis_funding_before: dict[str, Any] | None = None
    #: The full inputs of ONE settlement's FUNDING journal record (version 4),
    #: saved in the same save that notes ``aegis_funding_before`` and cleared
    #: only once the record is verifiably in the log. The booking's own save
    #: clears the guard but KEEPS this: between that save and the record's
    #: append a process death leaves the settlement booked with its evidence
    #: nowhere else -- the rate, mark, notional and side exist only in that
    #: record, and the owed entry the booking removed was the only durable
    #: statement of the leg they were charged on. This slot is what the next
    #: start re-evidences the record from, verifying every field against the
    #: recorder's own row, the minute's own digests and the ledger's own
    #: per-side totals. ``None`` on a file written before version 4.
    funding_evidence: dict[str, Any] | None = None
    #: Non-empty means DISPUTED. Cleared only by :meth:`resolve`, with a note.
    disputed: str | None = None
    #: Every operator resolution, with its mandatory note. Append-only evidence.
    resolutions: list[dict[str, str]] = field(default_factory=list)
    #: Per-leg last-observed instant, in integer ns. Section 6.8's stale-leg rule
    #: is defined on the two legs' observation times; `FuturesState` persists no
    #: such field, and adding one would change a store schema the frozen dry-run
    #: protocol exercises, so the carry package owns these instants itself.
    marked_at_ns: dict[str, int] = field(default_factory=dict)
    updated_at: str = ""

    @property
    def net_funding(self) -> Decimal:
        return self.funding_received - self.funding_paid

    @property
    def fees(self) -> Decimal:
        return self.spot.fees + self.perp.fees

    @property
    def slippage(self) -> Decimal:
        return self.spot.slippage + self.perp.slippage

    @property
    def realised(self) -> Decimal:
        return self.spot.realised + self.perp.realised

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": LEDGER_SCHEMA,
            "capital": str(self.capital),
            "free_cash": str(self.free_cash),
            "spot": self.spot.to_dict(),
            "perp": self.perp.to_dict(),
            "funding_received": str(self.funding_received),
            "funding_paid": str(self.funding_paid),
            "rebalance_cost": str(self.rebalance_cost),
            "quantity": str(self.quantity),
            "spot_entry": _text(self.spot_entry),
            "perp_entry": _text(self.perp_entry),
            "spot_principal": str(self.spot_principal),
            "perp_margin": str(self.perp_margin),
            "entry_basis": _text(self.entry_basis),
            "current_basis": _text(self.current_basis),
            "last_equity": _text(self.last_equity),
            "worst_equity": _text(self.worst_equity),
            "settled": list(self.settled),
            "open_instant_ns": self.open_instant_ns,
            "funding_owed": [dict(owed) for owed in self.funding_owed],
            "identity_gap": _text(self.identity_gap),
            "correction": None if self.correction is None else dict(self.correction),
            "aegis_funding_before": (
                None if self.aegis_funding_before is None else dict(self.aegis_funding_before)
            ),
            "funding_evidence": (
                None if self.funding_evidence is None else dict(self.funding_evidence)
            ),
            "disputed": self.disputed,
            "resolutions": [dict(r) for r in self.resolutions],
            "marked_at_ns": dict(sorted(self.marked_at_ns.items())),
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CarryLedgerState":
        schema = str(data.get("schema", ""))
        if schema not in LEDGER_SCHEMAS_READ:
            raise LedgerError(
                f"persisted carry ledger declares schema {schema!r}, not one of "
                f"{list(LEDGER_SCHEMAS_READ)}. A ledger this build cannot read is not one "
                "it may guess at."
            )
        if schema != "chimera.carry-ledger/1":
            correction = _correction(data.get("correction"))
        else:
            # Version 1 recorded no correction at all: unknown, so expired.
            correction = {"started_ns": CORRECTION_UNKNOWN_START, "target": None}
        # Versions 1 and 2 recorded no guard: unknown, which the resolve refuses.
        # Version 3 keeps its guard; from version 4 on the constant moves and
        # the guard's own readers must still find a version 3 file's one.
        aegis_before = (
            _aegis_funding_before(data.get("aegis_funding_before"))
            if schema in (LEDGER_SCHEMA, "chimera.carry-ledger/3")
            else None
        )
        # Versions before 4 recorded no funding evidence: a settlement booked
        # under one of them whose record is missing is not re-evidenceable, and
        # is refused rather than fabricated.
        funding_evidence = (
            _funding_evidence(data.get("funding_evidence"))
            if schema == LEDGER_SCHEMA
            else None
        )
        settled_raw = data.get("settled", [])
        if not isinstance(settled_raw, list):
            raise LedgerError("settled must be a list of settlement instants")
        try:
            settled = [int(instant) for instant in settled_raw]
        except (TypeError, ValueError) as exc:
            raise LedgerError(f"settled holds a non-integer instant: {settled_raw!r}") from exc

        marked_raw = data.get("marked_at_ns", {})
        if not isinstance(marked_raw, Mapping):
            raise LedgerError("marked_at_ns must be a mapping of leg to instant")
        try:
            marked = {str(k): int(v) for k, v in marked_raw.items()}
        except (TypeError, ValueError) as exc:
            raise LedgerError(
                f"marked_at_ns holds a non-integer instant: {marked_raw!r}"
            ) from exc

        opened_raw = data.get("open_instant_ns")
        try:
            opened = None if opened_raw is None else int(opened_raw)
        except (TypeError, ValueError) as exc:
            raise LedgerError(
                f"open_instant_ns holds a non-integer instant: {opened_raw!r}"
            ) from exc

        owed_raw = data.get("funding_owed", [])
        try:
            owed = [
                {
                    "instant_ns": int(entry["instant_ns"]),
                    "open_instant_ns": int(entry["open_instant_ns"]),
                    "perp": {str(k): str(v) for k, v in dict(entry["perp"]).items()},
                    **(
                        {"held_until_ns": int(entry["held_until_ns"])}
                        if "held_until_ns" in entry
                        else {}
                    ),
                }
                for entry in owed_raw
            ]
        except (KeyError, TypeError, ValueError) as exc:
            raise LedgerError(f"funding_owed holds a malformed entry: {owed_raw!r}") from exc

        disputed = data.get("disputed")
        return cls(
            capital=_decimal(data.get("capital", "0"), "capital"),
            free_cash=_decimal(data.get("free_cash", "0"), "free_cash"),
            spot=LegAccrual.from_dict(dict(data.get("spot", {})), "spot"),
            perp=LegAccrual.from_dict(dict(data.get("perp", {})), "perp"),
            funding_received=_decimal(data.get("funding_received", "0"), "funding_received"),
            funding_paid=_decimal(data.get("funding_paid", "0"), "funding_paid"),
            rebalance_cost=_decimal(data.get("rebalance_cost", "0"), "rebalance_cost"),
            quantity=_decimal(data.get("quantity", "0"), "quantity"),
            spot_entry=_optional_decimal(data.get("spot_entry"), "spot_entry"),
            perp_entry=_optional_decimal(data.get("perp_entry"), "perp_entry"),
            spot_principal=_spot_principal(data),
            perp_margin=_decimal(data.get("perp_margin", "0"), "perp_margin"),
            entry_basis=_optional_decimal(data.get("entry_basis"), "entry_basis"),
            current_basis=_optional_decimal(data.get("current_basis"), "current_basis"),
            last_equity=_optional_decimal(data.get("last_equity"), "last_equity"),
            worst_equity=_optional_decimal(data.get("worst_equity"), "worst_equity"),
            settled=settled,
            open_instant_ns=opened,
            funding_owed=owed,
            identity_gap=_optional_decimal(data.get("identity_gap"), "identity_gap"),
            correction=correction,
            aegis_funding_before=aegis_before,
            funding_evidence=funding_evidence,
            disputed=None if disputed is None else str(disputed),
            resolutions=[
                {str(k): str(v) for k, v in dict(r).items()}
                for r in data.get("resolutions", [])
            ],
            marked_at_ns=marked,
            updated_at=str(data.get("updated_at", "")),
        )


def _correction(raw: Any) -> dict[str, Any] | None:
    """A version 2 ``correction`` value, validated; malformed is refused."""
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise LedgerError(f"correction must be null or a mapping, not {raw!r}")
    try:
        started = raw["started_ns"]
        if isinstance(started, bool) or not isinstance(started, int) or started < 0:
            raise ValueError(started)
        target = raw.get("target")
        if target is not None:
            if _decimal(target, "correction.target") < ZERO:
                raise ValueError(target)
            target = str(target)
    except (KeyError, TypeError, ValueError) as exc:
        raise LedgerError(f"correction holds a malformed value: {raw!r}") from exc
    return {"started_ns": started, "target": target}


def _aegis_funding_before(raw: Any) -> dict[str, Any] | None:
    """A version 3 ``aegis_funding_before`` value, validated; malformed is refused."""
    if raw is None:
        return None
    if not isinstance(raw, Mapping) or set(raw) != {
        "instant_ns",
        "funding_adverse_streak",
        "funding_halt",
    }:
        raise LedgerError(f"aegis_funding_before holds a malformed value: {raw!r}")
    instant, streak, halt = (
        raw["instant_ns"],
        raw["funding_adverse_streak"],
        raw["funding_halt"],
    )
    if (
        isinstance(instant, bool)
        or not isinstance(instant, int)
        or isinstance(streak, bool)
        or not isinstance(streak, int)
        or streak < 0
        or not isinstance(halt, bool)
    ):
        raise LedgerError(f"aegis_funding_before holds a malformed value: {raw!r}")
    return {"instant_ns": instant, "funding_adverse_streak": streak, "funding_halt": halt}


#: The exact key set a version 4 ``funding_evidence`` slot carries: the
#: settlement's identity and economics, the window and minute it was booked in
#: and under, and Aegis's funding guard before it. The optional risk_mark is
#: added by the save that marks the booked settlement.
FUNDING_EVIDENCE_FIELDS: frozenset[str] = frozenset(
    {
        "instant_ns",
        "settlement_id",
        "symbol",
        "rate",
        "mark_price",
        "quantity",
        "side",
        "open_instant_ns",
        "booked_minute_ms",
        "um_minute_digest",
        "spot_minute_digest",
        "inputs_hash",
        "funding_adverse_streak",
        "funding_halt",
    }
)


def _funding_evidence(raw: Any) -> dict[str, Any] | None:
    """A version 4 ``funding_evidence`` value, validated; malformed is refused.

    The economics are finite decimal strings. Recovery checks the rate and price
    against the recorder and compares the recomputed flow to the booked totals.
    """
    if raw is None:
        return None
    if not isinstance(raw, Mapping) or set(raw) - {"risk_mark"} != FUNDING_EVIDENCE_FIELDS:
        raise LedgerError(f"funding_evidence holds a malformed value: {raw!r}")
    instant = raw["instant_ns"]
    opened = raw["open_instant_ns"]
    minute = raw["booked_minute_ms"]
    streak = raw["funding_adverse_streak"]
    if (
        isinstance(instant, bool)
        or not isinstance(instant, int)
        or isinstance(opened, bool)
        or not isinstance(opened, int)
        or isinstance(minute, bool)
        or not isinstance(minute, int)
        or isinstance(streak, bool)
        or not isinstance(streak, int)
        or streak < 0
        or not isinstance(raw["funding_halt"], bool)
        or str(raw["side"]) not in ("LONG", "SHORT")
    ):
        raise LedgerError(f"funding_evidence holds a malformed value: {raw!r}")
    for name in ("settlement_id", "symbol", "rate", "mark_price", "quantity"):
        value = raw[name]
        if not isinstance(value, str) or not value:
            raise LedgerError(f"funding_evidence holds a malformed value: {raw!r}")
    try:
        rate, mark_price, quantity = (
            Decimal(raw[name]) for name in ("rate", "mark_price", "quantity")
        )
    except InvalidOperation as exc:
        raise LedgerError(f"funding_evidence holds malformed decimals: {raw!r}") from exc
    if (
        not all(value.is_finite() for value in (rate, mark_price, quantity))
        or min(mark_price, quantity) <= ZERO
    ):
        raise LedgerError(f"funding_evidence holds invalid decimals: {raw!r}")
    for name in ("um_minute_digest", "spot_minute_digest", "inputs_hash"):
        value = raw[name]
        if not isinstance(value, str) or not value:
            raise LedgerError(f"funding_evidence holds a malformed value: {raw!r}")
    if "risk_mark" in raw:
        mark = raw["risk_mark"]
        if (
            not isinstance(mark, Mapping)
            or set(mark) - {"after_hash"} != {"before_hash", "at_ns"}
            or any(
                not isinstance(mark[key], str)
                or re.fullmatch(r"sha256:[0-9a-f]{64}", mark[key]) is None
                for key in mark.keys() & {"before_hash", "after_hash"}
            )
            or type(mark["at_ns"]) is not int
            or not MIN_CANONICAL_NS <= mark["at_ns"] <= MAX_CANONICAL_NS
        ):
            raise LedgerError(f"funding_evidence holds a malformed risk mark: {mark!r}")
    return dict(raw)


def _now_text(instant_ns: int | None) -> str:
    """The runner clock's instant as ISO-8601 UTC, or the epoch when unknown.

    Never ``datetime.now()``: section 2.4 forbids decision-path code from
    reading the wall clock, and a persisted timestamp that moves between a live
    run and its replay would break replay parity (section 10).
    """
    if instant_ns is None:
        return ""
    moment = datetime.fromtimestamp(instant_ns / 1_000_000_000, tz=timezone.utc)
    return moment.isoformat().replace("+00:00", "+00:00")


@dataclass
class CarryLedger:
    """Load, mutate and atomically persist a :class:`CarryLedgerState`."""

    path: Path | None
    state: CarryLedgerState
    outcome: LoadOutcome = LoadOutcome.MISSING
    #: Called with ``(file name, OSError)`` when :meth:`save` cannot persist,
    #: before :class:`LedgerError` would be raised. ``None`` keeps that error.
    #: The demo factory installs :func:`chimera.persistence.raise_persistence_failure`
    #: so the runner treats a failed write as a process failure (R1-i).
    on_persist_failure: Callable[[str, OSError], None] | None = field(
        default=None, repr=False, compare=False
    )

    # -- lifecycle ---------------------------------------------------------

    @classmethod
    def open(
        cls,
        path: str | Path | None,
        *,
        capital: Decimal,
        on_persist_failure: Callable[[str, OSError], None] | None = None,
    ) -> "CarryLedger":
        """Read the ledger if there is one; otherwise start one against ``capital``.

        An unreadable or schema-foreign file is **not** replaced by a fresh
        ledger. It loads as ``UNREADABLE`` with the position already disputed,
        and the file is left exactly as it was found.
        """
        ledger = cls._read(path, capital=capital)
        ledger.on_persist_failure = on_persist_failure
        return ledger

    @classmethod
    def _read(cls, path: str | Path | None, *, capital: Decimal) -> "CarryLedger":
        if path is None:
            return cls(
                path=None,
                state=CarryLedgerState(capital=capital, free_cash=capital),
                outcome=LoadOutcome.MISSING,
            )

        location = Path(path)

        def unreadable(exc: object) -> "CarryLedger":
            logger.critical(
                "Carry ledger at %s could not be read (%s). The position is DISPUTED and "
                "the file is left untouched: it is the only record of what this position "
                "did, and a ledger that resets itself is indistinguishable from one that "
                "never traded.",
                location,
                exc,
            )
            damaged = CarryLedgerState(capital=capital, free_cash=capital)
            damaged.disputed = f"ledger_unreadable: {exc}"
            return cls(path=location, state=damaged, outcome=LoadOutcome.UNREADABLE)

        # The READ decides whether there is a file, rather than `Path.exists()`
        # deciding first. `exists()` answers False for a path it merely could not
        # EXAMINE -- a parent that is not a directory, a symlink loop, a mount
        # that has gone away -- so a ledger on a degraded filesystem loaded as
        # MISSING, which this class states as "this campaign has never traded"
        # and hands out as `free_cash == capital`. `RiskEngine._load_state`
        # refuses the same substitution for its own file and says why.
        #
        # It became a safety boundary rather than only a bad report with R1-b:
        # `chimera.demo.risk_wiring.seed_or_reconcile_equity` reads this outcome
        # to decide whether a restart's persisted equity can be CHECKED at all,
        # and MISSING is the one answer that lets the check pass without any
        # accounting having been consulted. Absent must therefore mean absent.
        try:
            text = location.read_text(encoding="utf-8")
        except FileNotFoundError as exc:
            # Windows reports a path blocked by a non-directory ancestor as a
            # plain "not found", so the ancestor is asked before the absence is
            # believed. An ancestor that has simply not been created yet is not a
            # blockage: a ledger inside a state directory nothing has made yet is
            # genuinely absent, on both platforms.
            if _an_ancestor_is_not_a_directory(location):
                return unreadable(exc)
            return cls(
                path=location,
                state=CarryLedgerState(capital=capital, free_cash=capital),
                outcome=LoadOutcome.MISSING,
            )
        except OSError as exc:
            return unreadable(exc)

        try:
            data = json.loads(text)
            state = CarryLedgerState.from_dict(data)
        except (ValueError, ArithmeticError, LedgerError, KeyError, TypeError) as exc:
            return unreadable(exc)

        if state.capital != capital:
            state.disputed = (
                f"ledger_capital_mismatch: file says {state.capital}, configuration says "
                f"{capital}"
            )
        return cls(path=location, state=state, outcome=LoadOutcome.LOADED)

    def save(self, *, now_ns: int | None = None) -> None:
        """Write atomically: temp -> flush -> fsync -> replace.

        **A ledger that loaded UNREADABLE never writes itself back.** :meth:`open`
        promises it in terms -- "the file is left untouched: it is the only record
        of what this position did, and a ledger that resets itself is
        indistinguishable from one that never traded" -- and until this guard
        that promise held only for as long as nobody called ``save()``. The
        placeholder :meth:`open` returns carries ``free_cash == capital`` and no
        position, so persisting it destroys the cash record and replaces it with
        a ledger that says the campaign never traded. The operator ``resolve``
        command did exactly that: it cleared the ``ledger_unreadable`` dispute and
        saved, so the one command that exists to be the safe path was the one that
        erased the evidence.

        Refusing is louder than skipping: a caller that silently did not persist
        would believe it had.
        """
        if self.path is None:
            return
        if self.outcome is LoadOutcome.UNREADABLE:
            raise LedgerError(
                f"refusing to overwrite the carry ledger at {self.path}: it could not be "
                f"read ({self.state.disputed}), so this object holds a placeholder and "
                "not what the position did. Writing it would replace the only record of "
                "the campaign's cash with one that says it never traded. Repair or move "
                "the file by hand, with the damaged bytes preserved."
            )
        self.state.updated_at = _now_text(now_ns)
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        payload = json.dumps(self.state.to_dict(), indent=2, sort_keys=True) + "\n"
        try:
            # Inside the guard, for the reason `FuturesStore.save` gives.
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(temporary, "w", encoding="utf-8") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, self.path)
            # The rename, too, and not only the bytes. `os.replace` is atomic
            # with respect to a reader, but on a filesystem without global
            # metadata ordering it is not guaranteed DURABLE until the parent
            # directory is synced. Without this, a power loss can leave the
            # decision log's later fsync on disk and this rename not -- the one
            # crash that can genuinely produce a ledger holding less than the log
            # committed, which `DemoRunner._ledger_regressed_against_the_log`
            # would then report as deletion or tampering. Best effort: a
            # directory that cannot be opened for sync is not a reason to fail a
            # write that has already landed.
            try:
                directory = os.open(self.path.parent, os.O_RDONLY)
            except OSError:  # pragma: no cover - platform without directory fds
                pass
            else:
                try:
                    os.fsync(directory)
                finally:
                    os.close(directory)
        except OSError as exc:
            if self.on_persist_failure is not None:
                self.on_persist_failure(self.path.name, exc)
            raise LedgerError(
                f"could not persist the carry ledger to {self.path}: {exc}. Continuing "
                "would mean the next restart cannot know what this position did."
            ) from exc

    # -- dispute and resolution -------------------------------------------

    @property
    def disputed(self) -> str | None:
        return self.state.disputed

    def dispute(self, reason: str) -> None:
        """Raise a reconciliation dispute. The first reason is kept, not the last."""
        if not reason:
            raise LedgerError("a dispute must state a reason")
        if self.state.disputed is None:
            self.state.disputed = reason

    def resolve(self, note: str, *, now_ns: int | None = None) -> None:
        """Clear a dispute. The note is mandatory and is evidence."""
        if not note or not note.strip():
            raise LedgerError(
                "resolving a carry ledger dispute requires an operator note. The note is "
                "the evidence that a person looked at both legs and decided."
            )
        if self.state.disputed is None:
            raise LedgerError("there is no dispute to resolve")
        self.state.resolutions.append(
            {
                "cleared": self.state.disputed,
                "note": note.strip(),
                "at": _now_text(now_ns),
            }
        )
        self.state.disputed = None

    # -- booking -----------------------------------------------------------

    def book_position(
        self,
        *,
        spot_quantity: Decimal,
        spot_entry: Decimal,
        perp_quantity: Decimal,
        perp_entry: Decimal,
    ) -> Decimal:
        """Move the ledger to the position the LEGS hold, at the legs' own cost.

        **The one place principal and margin move.** It replaced ``book_entry``
        and ``book_reduction``, which were two different pieces of arithmetic
        reached by two different triggers -- and a third state, an increase, had
        no trigger at all. Every miss of that kind is the same defect: a
        transition nobody wrote a branch for.

        This takes LEVELS, not events. The spot inventory the position holds
        cost ``spot_quantity * spot_entry`` and the perpetual's 1x margin is
        ``perp_quantity * perp_entry``, where the two entry prices are the
        executors' own VWAPs (:class:`chimera.futures.domain.Position`'s
        ``entry_price``, maintained by ``apply_fill`` and left unchanged by a
        partial close). ``free_cash`` then moves by the CHANGE in those levels,
        and the same line of arithmetic covers every transition:

            open      0     -> Q.w        debits exactly Q.w
            increase  Q.w   -> Q'.w'      debits the increment at its own fill
            reduce    Q.w   -> (Q-c).w    credits c.w, the principal AT COST
            close     Q.w   -> 0          credits the whole principal
            reopen    0     -> Q''.w''    debits fresh, inheriting no basis

        There is no division, so a partial reduction releases margin exactly pro
        rata and the final one clears the exact remainder with no residue to
        accumulate -- the pro-rata branch that needed a fuzz test to hold it is
        gone rather than fixed.

        It is also **idempotent**: called again with the same levels it computes
        zero differences and moves nothing. That is what lets a reconciliation
        run after every cycle, and what makes a cycle that could not book
        (an asymmetric close, section 6.8) recoverable rather than lost -- the
        next cycle reconciles to the level, and levels do not remember how many
        calls it took to reach them.

        ``quantity`` stays the HEDGED quantity, ``min(spot, perp)``: it is what
        section 6.5's identity and the reports are defined on. The two
        principals are per leg precisely so that this method never has to
        invent a single quantity for a position whose legs disagree.

        Returns the signed cash moved, for the caller to record.
        """
        state = self.state
        if spot_quantity < ZERO or perp_quantity < ZERO:
            raise LedgerError(
                f"a leg cannot hold a negative quantity (spot {spot_quantity}, perp "
                f"{perp_quantity}); a position read this way is a store to dispute, "
                "not one to book"
            )
        if spot_quantity > ZERO and spot_entry <= ZERO:
            raise LedgerError(
                f"the spot leg holds {spot_quantity} at an entry price of {spot_entry}. "
                "Booking it would value real inventory at nothing and credit the "
                "difference to free cash on the next reduction"
            )
        if perp_quantity > ZERO and perp_entry <= ZERO:
            raise LedgerError(
                f"the perpetual leg holds {perp_quantity} at an entry price of "
                f"{perp_entry}. Booking it would post no margin for a real short"
            )

        principal = spot_quantity * spot_entry
        margin = perp_quantity * perp_entry
        moved = (principal - state.spot_principal) + (margin - state.perp_margin)
        state.free_cash -= moved
        state.spot_principal = principal
        state.perp_margin = margin

        state.quantity = min(spot_quantity, perp_quantity)
        if state.quantity > ZERO:
            state.spot_entry = spot_entry
            state.perp_entry = perp_entry
            # Re-derived rather than kept: an increase moves both VWAPs, and an
            # entry basis left at the first fill's would make section 6.5's
            # identity disagree with the legs by the whole size of the increment.
            state.entry_basis = perp_entry - spot_entry
            if state.current_basis is None:
                state.current_basis = state.entry_basis
        else:
            # No hedged quantity: the identity has nothing to check and a
            # retained entry basis would be inherited by the next position.
            state.spot_entry = None
            state.perp_entry = None
            state.entry_basis = None
            state.current_basis = None
        return -moved

    def book_funding(self, instant_ns: int, flow: Decimal) -> Decimal:
        """Book one settlement's signed flow. Returns 0 if already booked.

        Deduplicated by settlement instant, and the instants are persisted, so a
        restart between the venue's settlement and this ledger's save cannot book
        it twice.
        """
        owed = self.owed_for(instant_ns)
        if owed is not None:
            # Resolved by this row, booked or not, in the save that books it.
            self.state.funding_owed.remove(owed)
        before = self.state.aegis_funding_before
        if before is not None and before["instant_ns"] == int(instant_ns):
            # Its settlement is booked here: in the same save, the guard it
            # recorded stops being evidence about anything torn.
            self.state.aegis_funding_before = None
        if instant_ns in self.state.settled:
            return ZERO
        self.state.settled.append(instant_ns)
        self.state.free_cash += flow
        if flow < ZERO:
            self.state.funding_paid += -flow
        elif flow > ZERO:
            self.state.funding_received += flow
        return flow

    def owe_funding(
        self, instant_ns: int, *, open_instant_ns: int, perp: Mapping[str, Any]
    ) -> bool:
        """Record that ``instant_ns`` was crossed holding ``perp``. False if already owed."""
        if any(owed["instant_ns"] == int(instant_ns) for owed in self.state.funding_owed):
            return False
        self.state.funding_owed.append(
            {
                "instant_ns": int(instant_ns),
                "open_instant_ns": int(open_instant_ns),
                "perp": {str(k): str(v) for k, v in perp.items()},
            }
        )
        return True

    def release_owed(self, instant_ns: int) -> bool:
        """Forget that ``instant_ns`` is owed, unbooked. False if it was not owed."""
        for owed in self.state.funding_owed:
            if owed["instant_ns"] == int(instant_ns):
                self.state.funding_owed.remove(owed)
                return True
        return False

    def end_owed(self, until_ns: int) -> bool:
        """Record that every owed leg stopped being held at ``until_ns``. False if
        none was owed. An entry already ended keeps the earlier bound."""
        ended = False
        for owed in self.state.funding_owed:
            if "held_until_ns" not in owed:
                owed["held_until_ns"] = int(until_ns)
                ended = True
        return ended

    def owed_for(self, settlement_ns: int) -> dict[str, Any] | None:
        """The owed instant a settlement stamped ``settlement_ns`` answers, if any.

        The feed's own rule (`FeedCursor.funding_pending`): an instant is answered
        by a row stamped at it or within the minute after it, never before it.
        """
        for owed in self.state.funding_owed:
            if owed["instant_ns"] <= int(settlement_ns) < owed["instant_ns"] + _MINUTE_NS:
                return owed
        return None

    def book_costs(
        self,
        *,
        leg: str,
        fee: Decimal = ZERO,
        slippage: Decimal = ZERO,
        realised: Decimal = ZERO,
        rebalance: bool = False,
    ) -> None:
        """Attribute a fill's frictions and realisation to one leg.

        **Slippage is measured, not spent.** Adopted as amendment A12
        (`docs/amendment_a12_recorded_quote_slippage.md`), which is the authority
        for what follows; until that amendment this docstring was the only place
        the question had been answered, and an engineering argument in a
        docstring is not an adopted decision. It is accumulated and reported, and
        it does NOT move ``free_cash``. Section 6.5 defines it as "the difference
        between the fill price and the mid at decision" -- a measurement of a
        price, not a transfer -- and in this build that difference is already
        inside the price every other term is computed from.
        :class:`~chimera.futures.fills.RecordedQuoteFillModel` says so in terms:
        "A BUY crosses to the recorded ask and a SELL to the recorded bid, and
        the configured slippage is applied *on top of* that crossing." So the
        executor's VWAP -- which :meth:`book_position` values the inventory and
        the margin at, and which ``Position.apply_fill`` realises PnL against --
        is the slipped price. Deducting the measured slippage as well charged
        the crossing twice.

        Section 6.6's cash line does read ``- slippage_paid``, and it is right
        for the model it was written for. The frozen arithmetic in
        :mod:`chimera.carry.accounting` fills at ``entry.spot_fill`` and charges
        ``spot_notional * costs.spot_slippage`` as a SEPARATE modelled friction
        on an un-slipped notional; there the two terms are disjoint. The demo
        fills against a recorded book, so its notional is the slipped one and the
        second term is money already inside the first. Booking at the executed
        price and reporting the slippage beside it satisfies both sections; going
        on to spend it satisfied neither.

        The error was not cosmetic. It grew monotonically with turnover and it
        reached ``risk.update_equity``, so a campaign that traded enough would
        have halted on a drawdown limit against cash it had never spent -- the
        same phantom-equity failure as the un-booked close, arriving slowly
        instead of all at once.
        """
        accrual = self._leg(leg)
        accrual.fees += fee
        accrual.slippage += slippage
        accrual.realised += realised
        self.state.free_cash -= fee
        self.state.free_cash += realised
        if rebalance:
            self.state.rebalance_cost += fee + slippage

    def _leg(self, leg: str) -> LegAccrual:
        if leg == "spot":
            return self.state.spot
        if leg == "perp":
            return self.state.perp
        raise LedgerError(f"unknown leg {leg!r}; the carry position has exactly spot and perp")

    def note_open_instant(self, *, flat: bool, instant_ns: int) -> None:
        """Move section 6.9's funding window with the position it belongs to.

        ``instant_ns`` is the instant the position came into EXISTENCE, which is
        the minute's CLOSE -- the price a leg fills at. The caller converts; this
        method stores what it is given and never guesses which end of a minute it
        was handed.

        Set when a flat position becomes non-flat, cleared when it returns to
        flat, and left alone in between -- so a position that is increased,
        corrected or rebalanced keeps the instant it was OPENED at, which is what
        ``open_instant < settlement <= now`` names.

        Clearing on flat is the half that matters. Without it a position that
        closed and later reopened would carry the FIRST open's instant, and a
        settlement that fell in the gap -- while nothing was held -- would land
        inside the window and be charged against the second position. The
        settlement instants already in :attr:`CarryLedgerState.settled` happen to
        cover the common case, but only because the runner books each settlement
        as it passes; the window is what makes the answer right by construction
        rather than by luck.
        """
        if flat:
            self.state.open_instant_ns = None
        elif self.state.open_instant_ns is None:
            self.state.open_instant_ns = int(instant_ns)

    def begin_correction(self, started_ns: int, target: Decimal | None) -> bool:
        """Record that the position became PARTIAL at ``started_ns``. True if new.

        An existing correction is kept: its start is the deadline's anchor, and
        moving it would hand the imbalance a fresh budget (R1-i).
        """
        if self.state.correction is not None:
            return False
        self.state.correction = {
            "started_ns": int(started_ns),
            "target": None if target is None or target <= ZERO else str(target),
        }
        return True

    def note_aegis_funding_before(
        self, instant_ns: int, *, funding_adverse_streak: int, funding_halt: bool
    ) -> None:
        """Record Aegis's funding guard before the settlement at ``instant_ns``
        is noted (R1-i). The caller saves it before the executor books it."""
        self.state.aegis_funding_before = {
            "instant_ns": int(instant_ns),
            "funding_adverse_streak": int(funding_adverse_streak),
            "funding_halt": bool(funding_halt),
        }

    def note_funding_evidence(self, evidence: Mapping[str, Any]) -> None:
        """Record one settlement's FUNDING-record inputs (version 4), before
        the executor books it. The caller saves it in the same save that
        notes Aegis's guard; the booking's own save keeps it, and only the
        save that follows the record's append clears it.

        The keys are exactly :data:`FUNDING_EVIDENCE_FIELDS`; the caller is
        the one place that holds every one of them, assembled from the row it
        just read, the leg that row is charged on and the minute it is booking
        in. Nothing here computes or rewrites a value: this ledger is the
        durable witness, not the authority.
        """
        self.state.funding_evidence = _funding_evidence(evidence)

    def clear_funding_evidence(self, instant_ns: int) -> bool:
        """Forget the evidence slot for the settlement at ``instant_ns``, and no
        other. True if this call removed it.

        Cleared only once the FUNDING record is verifiably in the log: the
        slot's whole purpose is to survive every window between the booking's
        save and that record, so nothing else may remove it -- not the booking
        (which clears the guard in the same save), and not a start that merely
        found the ledger ahead of the log.
        """
        evidence = self.state.funding_evidence
        if evidence is None or evidence["instant_ns"] != int(instant_ns):
            return False
        self.state.funding_evidence = None
        return True

    def end_correction(self) -> bool:
        """The position is no longer PARTIAL. True if a correction was cleared."""
        if self.state.correction is None:
            return False
        self.state.correction = None
        return True

    def note_leg_mark(self, leg: str, instant_ns: int) -> None:
        """Record when a leg was last observed, for the stale-leg rule."""
        self._leg(leg)  # validates the name
        self.state.marked_at_ns[leg] = int(instant_ns)

    def stale_leg(self, *, tolerance_ns: int) -> str | None:
        """The leg whose last observation lags the other by more than ``tolerance_ns``."""
        spot = self.state.marked_at_ns.get("spot")
        perp = self.state.marked_at_ns.get("perp")
        if spot is None or perp is None:
            return None
        if spot - perp > tolerance_ns:
            return "perp"
        if perp - spot > tolerance_ns:
            return "spot"
        return None

    # -- marking and the running identity ----------------------------------

    def mark(self, *, spot_close: Decimal, perp_close: Decimal, equity: Decimal) -> Decimal:
        """Mark the position, update the basis and the worst equity, return equity."""
        self.state.current_basis = perp_close - spot_close
        self.state.last_equity = equity
        if self.state.worst_equity is None or equity < self.state.worst_equity:
            self.state.worst_equity = equity
        return equity

    def check_identity(
        self,
        *,
        spot_close: Decimal,
        perp_close: Decimal,
        tolerance: Decimal = IDENTITY_TOLERANCE,
    ) -> Decimal:
        """``Q * (basis_entry - basis_now)`` against the two legs' marked PnL.

        Returns the residual. A residual wider than ``tolerance`` raises a
        dispute: the two legs disagree about what the position is worth, and an
        unexplained disagreement is not something to average away.
        """
        if self.state.entry_basis is None or self.state.spot_entry is None:
            self.state.identity_gap = None
            return ZERO
        if self.state.perp_entry is None:
            self.state.identity_gap = None
            return ZERO

        quantity = self.state.quantity
        basis_now = perp_close - spot_close
        from_basis = quantity * (self.state.entry_basis - basis_now)
        spot_pnl = quantity * (spot_close - self.state.spot_entry)
        perp_pnl = quantity * (self.state.perp_entry - perp_close)
        residual = from_basis - (spot_pnl + perp_pnl)
        self.state.identity_gap = residual
        if abs(residual) > tolerance:
            self.dispute(
                f"identity_violation: Q*(basis_entry - basis_now) = {from_basis} but the "
                f"legs mark to {spot_pnl + perp_pnl} (residual {residual}, tolerance "
                f"{tolerance})"
            )
        return residual

    def snapshot(self) -> dict[str, Any]:
        """The ledger as a plain mapping, for the decision log and the reports."""
        return replace(self.state).to_dict()
