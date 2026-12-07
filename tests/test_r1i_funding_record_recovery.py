"""P1 #2: a funding settlement booked by a halted start keeps its record.

The principal scenario is the one the PR review named: a crash inside the
halted start's funding booking -- ``_complete_interrupted_touch ->
_book_owed_funding -> _settle_funding(stalled=True)`` -- can leave the
settlement economically booked on the carry ledger without the ``FUNDING``
journal record that is the only place its rate, mark, notional, side and
signed flow exist. The booking's own save clears ``aegis_funding_before``
and removes the owed entry, so nothing left on disk says the instant was
mid-flight, and ``settled`` membership makes every later path skip it.

Two worlds reach the same booking through different halted starts:

* the **touch** world: the carry is held into the 08:00 instant, the row is
  late, a spiked mark touches during the deferral pass, and the process
  dies between the touch's record and its flatten. The restart closes the
  perpetual on the touched minute's own book, the spot order is refused on
  a spot book that did not arrive -- the persisted asymmetric close -- and
  books the settlement the row now answers;
* the **switch** world: the deferral pass halts on an engaged kill switch
  with the position held, an operator flattens while halted, and the row
  lands. The next start books the settlement on the flattened leg -- no
  dispute anywhere, Aegis already halted.

The crash points are injected on the booking start's own instances, each
one boundary of the booking protocol:

* ``after_note`` dies once Aegis has counted the settlement but before the
  carry ledger's save -- the executor is booked, the ledger is not, the
  torn window ``resolve --ledger funding_booking_torn`` exists for;
* ``after_ledger_save`` dies between the booked ledger's save and the
  equity Aegis is told -- booked, counted, no record;
* ``after_update_equity`` dies once Aegis holds the equity too -- booked,
  counted, equity moved, no record;
* ``at_append`` dies inside the append that would write the record.

``Killed`` is a ``BaseException``: nothing in the runner catches it, so the
death is a process death at the boundary, not an exception the code under
test absorbs.

The invariant under test is the merge blocker's own sentence: one debit,
one Aegis accounting, one ``FUNDING`` record with a verifiable sum. The
recovery start -- a fresh ``DemoRunner`` over the files the dead one left
-- must reach it whatever the crash point was, and a second recovery must
find nothing left to do.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from chimera.demo.decision_log import verify_log
from chimera.demo.fixtures import MinuteShape
from chimera.demo.reports import daily_report
from chimera.demo.runner import RecordKind, RunnerState
from chimera.persistence import PersistenceFailure
from tests.demo_harness import DAY, NEXT_DAY, campaign_config
from tests.test_r1g_recorder_runner_cadence import (
    DUE,
    INSTANT,
    PAY,
    funding_world,
    held_over_the_instant,
    legs,
    m,
    settle_off_schedule,
    spike_mark,
    window_through,
)

#: The row lands stamped exactly at the instant: a row stamped even 3 ms
#: after it answers nothing once a touch ended the leg (RR-1), so the
#: off-schedule shape would resolve the owed entry unbooked instead of
#: exercising the booking. The settlement instant in nanoseconds:
STAMP_NS = INSTANT * 1_000_000

#: The fields a FUNDING record exists to carry: the merge blocker's own
#: list -- the settlement's identity, side, quantity, rate, mark, notional
#: and signed flow, with the direction stated in words.
EVIDENCE_FIELDS = (
    "settlement_id",
    "side",
    "quantity",
    "rate",
    "mark_price",
    "notional",
    "cash_flow",
    "direction",
)

#: The crash points that leave the settlement booked with no record.
RECORDLESS_POINTS = ("after_ledger_save", "after_update_equity", "at_append")


class Killed(BaseException):
    """The process dies here: nothing in the runner catches it."""


# --------------------------------------------------------------------------- #
# the two worlds
# --------------------------------------------------------------------------- #
def dead_between_touch_and_flatten(where: Path):
    """The touch world's dying process: held over the instant, a spiked mark
    touching during the deferral pass, dead between the record and the
    flatten it announced."""
    live = held_over_the_instant(where)
    spike_mark(live, DUE)

    def died_before_flatten(*args, **kwargs):
        raise Killed

    live.runner.position.emergency_reduce = died_before_flatten
    with pytest.raises(Killed):
        live.runner.catch_up()
    assert [r for r in live.records() if r["kind"] == "LIQUIDATION_TOUCH"]
    assert legs(live.runner) != (0, 0)
    return live


def flattened_under_the_switch(where: Path):
    """The switch world's halted campaign: the deferral pass halts on an
    engaged kill switch with the position held, an operator flattens while
    halted, and the row lands. The next start books the owed settlement on
    the flattened leg -- no dispute anywhere, Aegis already halted."""
    live = held_over_the_instant(where)
    switch = Path(live.runner.risk._kill_switch_path)
    switch.parent.mkdir(parents=True, exist_ok=True)
    switch.write_text("drill", encoding="utf-8")
    live.runner.catch_up()
    assert live.runner.state is RunnerState.HALT
    live.runner.shutdown("kill switch drill")

    again = funding_world(where, through=DUE + 2, start=False)
    settle_off_schedule(again, PAY, 0)
    assert again.runner.start() is RunnerState.HALT
    assert legs(again.runner) != (0, 0)  # the owed leg is still held: nothing books
    again.runner.flatten("operator flatten while the switch is engaged")
    assert legs(again.runner) == (0, 0)
    again.runner.shutdown("flattened for the drill")
    return again


def recovery_world(where: Path):
    """A new process over the files, in the touch world's shape: the touched
    minute's SPOT row landed without its book, so the recovery closes the
    perpetual only, and the 08:00 row is stamped just off the instant."""
    again = funding_world(where, through=DUE + 2, start=False)
    shapes = window_through(DUE + 2)
    shapes[f"spot:{DAY}"] = {
        **shapes[f"spot:{DAY}"],
        DUE: MinuteShape(book=False),
    }
    again.feed.write_days([DAY], shapes=shapes)
    settle_off_schedule(again, PAY, 0)
    return again


def switch_world(where: Path):
    """A new process over the switch world's files, with the row in place."""
    again = funding_world(where, through=DUE + 2, start=False)
    settle_off_schedule(again, PAY, 0)
    return again


def twin_of(where: Path, target: Path) -> None:
    """Copy the crashed world's files, so the control twin runs over the
    same state without ever touching the crashed world's own."""
    shutil.rmtree(target, ignore_errors=True)
    shutil.copytree(where, target)
    lock = target / "state" / "runner.lock"
    if lock.exists():
        lock.unlink()


# --------------------------------------------------------------------------- #
# the crash points
# --------------------------------------------------------------------------- #
def arm(monkeypatch, runner, point: str, *, die_at_call: int = 1):
    """Arm one crash point inside the booking start. The risk engine is
    built inside ``start()``, so Aegis-side injections sit on the class and
    count the calls the booking start itself makes; the append injection
    sits on the runner instance, which survives. Returns the disarm
    callable; a disarmed patch runs the original untouched.

    ``die_at_call`` names which ``update_equity`` call of the booking start
    is the booking's own: the first in the switch world, where nothing
    marks before the booking, and the second in the touch world, where the
    recovery flatten's mark comes first."""
    from chimera.risk import RiskEngine

    armed = {"yes": True}
    calls: list[float] = []

    if point == "after_note":
        original = RiskEngine.note_funding_settlement

        def dying_note(self, *args, **kwargs):
            result = original(self, *args, **kwargs)
            if armed["yes"]:
                raise Killed
            return result

        monkeypatch.setattr(RiskEngine, "note_funding_settlement", dying_note)
    elif point in ("after_ledger_save", "after_update_equity"):
        original_update = RiskEngine.update_equity

        def dying_update(self, equity, *args, **kwargs):
            if armed["yes"]:
                calls.append(equity)
                if len(calls) == die_at_call:
                    if point == "after_ledger_save":
                        raise Killed
                    # after_update_equity: Aegis is told, then the process dies.
                    original_update(self, equity, *args, **kwargs)
                    raise Killed
            return original_update(self, equity, *args, **kwargs)

        monkeypatch.setattr(RiskEngine, "update_equity", dying_update)
    elif point == "at_append":
        original_append = runner._append

        def dying_append(kind, minute_ns, payload):
            if kind is RecordKind.FUNDING:
                raise Killed
            return original_append(kind, minute_ns, payload)

        runner._append = dying_append
    else:  # pragma: no cover - the parametrization is closed
        raise AssertionError(f"unknown crash point {point!r}")

    def disarm() -> None:
        armed["yes"] = False

    return disarm


# --------------------------------------------------------------------------- #
# the measurements
# --------------------------------------------------------------------------- #
def funding_block(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The FUNDING records for the settlement under test."""
    return [
        r["funding"]
        for r in records
        if r["kind"] == "FUNDING"
        and r.get("funding", {}).get("settlement_instant_ns") == STAMP_NS
    ]


def stores(where: Path) -> dict[str, Any]:
    """Every store, read off the files themselves."""
    state = Path(where) / "state"
    return {
        "carry_ledger": json.loads((state / "carry_ledger.json").read_text(encoding="utf-8")),
        "risk": json.loads((state / "risk.json").read_text(encoding="utf-8")),
        "perp_store": json.loads((state / "perp_store.json").read_text(encoding="utf-8")),
    }


def assert_stores_match(live: Path, control: Path) -> None:
    actual, expected = stores(live), stores(control)
    # updated_at records the persist time, which can differ after a restart.
    for snapshot in (actual, expected):
        snapshot["risk"].pop("updated_at")
    assert actual == expected


def assert_one_truthful_record(
    where: Path, records: list[dict[str, Any]], expected: dict[str, Any]
) -> None:
    """The merge blocker's sentence, as an assertion: exactly one FUNDING
    record, its evidence the control's, one debit on both ledgers, one
    Aegis accounting."""
    booked = funding_block(records)
    assert len(booked) == 1, "the settlement's record did not survive the crash"
    for field_name in EVIDENCE_FIELDS:
        assert booked[0][field_name] == expected[field_name], field_name
    on_disk = stores(where)
    assert on_disk["carry_ledger"]["settled"] == [STAMP_NS]
    assert (
        on_disk["carry_ledger"]["funding_paid"] == expected["funding_paid_total"]
    ), "the carry ledger's paid funding disagrees with the record it keeps"
    assert on_disk["perp_store"]["ledger"]["applied_funding"], "the executor never booked it"
    assert (
        on_disk["risk"]["funding_adverse_streak"] == 1
    ), "Aegis counted it twice or not at all"


# --------------------------------------------------------------------------- #
# the control twins
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("world", ["touch", "switch"])
def test_the_uninterrupted_booking_writes_one_full_record(tmp_path, world):
    """The control, in both worlds: no crash, and the halted start's booking
    writes one FUNDING record whose evidence the journal can stand behind."""
    if world == "touch":
        dead_between_touch_and_flatten(tmp_path / "live")
        twin = recovery_world
    else:
        flattened_under_the_switch(tmp_path / "live")
        twin = switch_world

    again = twin(tmp_path / "live")
    assert again.runner.start() is RunnerState.HALT
    booked = funding_block(again.records())
    assert len(booked) == 1
    for field_name in EVIDENCE_FIELDS:
        assert booked[0][field_name] not in (None, ""), field_name
    assert booked[0]["direction"] == "paid"
    on_disk = stores(tmp_path / "live")
    assert on_disk["carry_ledger"]["settled"] == [STAMP_NS]
    assert on_disk["carry_ledger"]["funding_owed"] == []
    assert on_disk["risk"]["funding_adverse_streak"] == 1


@pytest.mark.parametrize("world", ["touch", "switch"])
@pytest.mark.parametrize("point", RECORDLESS_POINTS)
def test_a_crash_inside_the_booking_keeps_one_funding_record(
    tmp_path, monkeypatch, world, point
):
    """The merge blocker itself. A process death anywhere between the booked
    ledger's save and the record's append leaves the settlement booked and
    counted with no FUNDING record -- and the recovery start over the
    files it left must still reach one truthful record."""
    if world == "touch":
        dead_between_touch_and_flatten(tmp_path / "live")
        twin, again_twin = recovery_world, recovery_world
    else:
        flattened_under_the_switch(tmp_path / "live")
        twin, again_twin = switch_world, switch_world

    # The control twin, over a copy of the same files: what an uninterrupted
    # booking reaches is the reference for every assertion below.
    twin_of(tmp_path / "live", tmp_path / "control")
    control = twin(tmp_path / "control")
    assert control.runner.start() is RunnerState.HALT
    expected = funding_block(control.records())[0]

    again = again_twin(tmp_path / "live")
    # The touch world's booking start marks once before it books -- the
    # recovery flatten's own -- so its booking's equity update is the SECOND
    # call; the switch world's books first thing, so its is the FIRST.
    disarm = arm(monkeypatch, again.runner, point, die_at_call=2 if world == "touch" else 1)
    with pytest.raises(Killed):
        again.runner.start()
    disarm()

    # The recovery: a fresh process over the files the dead one left.
    third = again_twin(tmp_path / "live")
    third.runner.start()
    assert_one_truthful_record(tmp_path / "live", third.records(), expected)

    # A second recovery finds nothing left to do.
    recovered_stores = stores(tmp_path / "live")
    fourth = again_twin(tmp_path / "live")
    fourth.runner.start()
    assert len(funding_block(fourth.records())) == 1
    assert stores(tmp_path / "live") == recovered_stores


def test_the_torn_window_resolves_to_one_record_too(tmp_path, monkeypatch):
    """The other half of the protocol: a death before the carry ledger's
    save leaves the executor booked and the ledger not -- the torn window.
    Its existing clearing path re-books the flow, and the recovery must
    complete the record the resolution could not name."""
    flattened_under_the_switch(tmp_path / "live")

    twin_of(tmp_path / "live", tmp_path / "control")
    control = switch_world(tmp_path / "control")
    assert control.runner.start() is RunnerState.HALT
    expected = funding_block(control.records())[0]

    again = switch_world(tmp_path / "live")
    disarm = arm(monkeypatch, again.runner, "after_note")
    with pytest.raises(Killed):
        again.runner.start()
    disarm()

    third = switch_world(tmp_path / "live")
    assert third.runner.start() is RunnerState.HALT
    assert str(third.runner.position.ledger.disputed).startswith("funding_booking_torn")
    third.runner.resolve_ledger(
        "funding_booking_torn", "the torn settlement re-booked from its row"
    )
    third.runner.shutdown("resolved")

    fourth = switch_world(tmp_path / "live")
    fourth.runner.start()
    assert_one_truthful_record(tmp_path / "live", fourth.records(), expected)
    fifth = switch_world(tmp_path / "live")
    fifth.runner.start()
    assert len(funding_block(fifth.records())) == 1


# --------------------------------------------------------------------------- #
# fabrication and tampering are refused, never written around
# --------------------------------------------------------------------------- #
def test_a_row_that_changed_after_the_booking_is_refused_not_written(tmp_path, monkeypatch):
    """Negative control. The recorder's row is the primary evidence: a rate
    that is not the one the settlement was booked from must refuse the record
    and preserve every byte, for as many starts as it takes."""
    flattened_under_the_switch(tmp_path / "live")

    again = switch_world(tmp_path / "live")
    disarm = arm(monkeypatch, again.runner, "after_update_equity", die_at_call=1)
    with pytest.raises(Killed):
        again.runner.start()
    disarm()

    # The row rewritten between the booking and the recovery: a different
    # rate for the same stamped instant. The tamper is applied to the files
    # the RECOVERY process will read, after its world is built -- building
    # the world rewrites the feed, so an earlier tamper would be undone.
    third = switch_world(tmp_path / "live")
    path = third.feed.normalizer.settlements_path("um")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    for row in rows:
        if row["funding_time_ms"] == INSTANT:
            row["funding_rate"] = "0.0009"
    path.write_text(
        "".join(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n" for row in rows),
        encoding="utf-8",
    )
    before = stores(tmp_path / "live")
    assert third.runner.start() is RunnerState.HALT
    assert third.runner.halt_reason.startswith("funding_evidence_unverifiable")
    assert "rate" in third.runner.halt_reason
    assert len(funding_block(third.records())) == 0, "a changed row wrote a record"
    assert stores(tmp_path / "live") == before, "a refusal changed the files"

    # The refusal is idempotent: a second start over files still holding the
    # changed row names the same finding. The world's own rebuild rewrites
    # the feed, so the tamper is re-applied to the files it will read.
    fourth = switch_world(tmp_path / "live")
    path = fourth.feed.normalizer.settlements_path("um")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    for row in rows:
        if row["funding_time_ms"] == INSTANT:
            row["funding_rate"] = "0.0009"
    path.write_text(
        "".join(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n" for row in rows),
        encoding="utf-8",
    )
    fourth.runner.start()
    assert fourth.runner.halt_reason.startswith("funding_evidence_unverifiable")
    assert len(funding_block(fourth.records())) == 0


def test_a_recorded_minute_that_changed_after_the_booking_is_refused(tmp_path, monkeypatch):
    """Negative control. The booked minute's own digests are re-read: a
    recorded file rewritten since the booking must refuse the record rather
    than carry evidence nobody can verify."""
    import pandas as pd

    flattened_under_the_switch(tmp_path / "live")

    again = switch_world(tmp_path / "live")
    disarm = arm(monkeypatch, again.runner, "after_update_equity", die_at_call=1)
    with pytest.raises(Killed):
        again.runner.start()
    disarm()

    # The booked minute's perpetual close rewritten after the death -- applied
    # to the files the RECOVERY process reads, after its world is built, so
    # the world's own rewrite cannot undo it. The minute is the slot's own
    # `booked_minute_ms`, read from the ledger rather than guessed.
    third = switch_world(tmp_path / "live")
    slot = stores(tmp_path / "live")["carry_ledger"]["funding_evidence"]
    minute_ms = int(slot["booked_minute_ms"])
    path = third.feed.normalizer.parquet_path("um", DAY)
    frame = pd.read_parquet(path)
    frame.loc[frame["minute_open_ms"] == minute_ms, "kline_close"] = (
        frame.loc[frame["minute_open_ms"] == minute_ms, "kline_close"] + 7.0
    )
    frame.to_parquet(path, index=False)
    before = stores(tmp_path / "live")
    assert third.runner.start() is RunnerState.HALT
    assert third.runner.halt_reason.startswith("funding_evidence_unverifiable")
    assert "digest" in third.runner.halt_reason
    assert len(funding_block(third.records())) == 0
    assert stores(tmp_path / "live") == before


def test_a_risk_state_that_contradicts_the_booking_order_is_refused(tmp_path, monkeypatch):
    """Negative control. Aegis's guard is proved from the slot's recorded
    prior: a risk.json that reads as neither that prior nor that prior carried
    through the settlement contradicts the code's own order (the note persists
    before the ledger's save) and refuses the record."""
    flattened_under_the_switch(tmp_path / "live")

    again = switch_world(tmp_path / "live")
    disarm = arm(monkeypatch, again.runner, "after_update_equity", die_at_call=1)
    with pytest.raises(Killed):
        again.runner.start()
    disarm()

    # The guard rewritten to a streak nothing in this booking could have
    # reached: the slot says the prior was 0, the note makes it 1, and the
    # file says 5.
    risk_path = tmp_path / "live" / "state" / "risk.json"
    payload = json.loads(risk_path.read_text(encoding="utf-8"))
    payload["funding_adverse_streak"] = 5
    risk_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    third = switch_world(tmp_path / "live")
    assert third.runner.start() is RunnerState.HALT
    assert "funding" in third.runner.halt_reason
    assert len(funding_block(third.records())) == 0, "a contradicting guard wrote a record"


def test_a_settlement_without_evidence_on_an_older_ledger_is_refused(tmp_path, monkeypatch):
    """Negative control and the compatibility rule. A settled instant with no
    FUNDING record on a ledger written before version 4 holds no evidence, so
    the record is refused with the reason named -- never fabricated. The one
    lawful recordless state is a torn resolution's own completion."""
    flattened_under_the_switch(tmp_path / "live")

    again = switch_world(tmp_path / "live")
    disarm = arm(monkeypatch, again.runner, "after_update_equity", die_at_call=1)
    with pytest.raises(Killed):
        again.runner.start()
    disarm()

    # The ledger rewritten as its version 3 self: the booking is there, the
    # evidence slot is not.
    ledger_path = tmp_path / "live" / "state" / "carry_ledger.json"
    payload = json.loads(ledger_path.read_text(encoding="utf-8"))
    payload["schema"] = "chimera.carry-ledger/3"
    payload.pop("funding_evidence")
    ledger_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    third = switch_world(tmp_path / "live")
    assert third.runner.start() is RunnerState.HALT
    assert third.runner.halt_reason.startswith(
        "funding_record_unrecoverable"
    ), third.runner.halt_reason
    assert len(funding_block(third.records())) == 0, "a record was invented for a /3 ledger"
    settled = json.loads(ledger_path.read_text(encoding="utf-8"))["settled"]
    assert settled, "the booking itself is untouched by the refusal"


def test_the_daily_report_of_a_re_evidenced_campaign_is_the_controls(tmp_path, monkeypatch):
    """Finding C, executably. The re-evidenced record's day is its own
    ``minute``'s day, and the day's funding split -- paid, received,
    settlement count, cumulative close, and the record count -- is exactly the
    uninterrupted control's: the recovery adds the evidence the crash lost,
    and moves no money the report can see."""
    flattened_under_the_switch(tmp_path / "live")
    twin_of(tmp_path / "live", tmp_path / "control")
    control = switch_world(tmp_path / "control")
    assert control.runner.start() is RunnerState.HALT
    reference = daily_report(tmp_path / "control" / "state", DAY)["funding"]

    again = switch_world(tmp_path / "live")
    disarm = arm(monkeypatch, again.runner, "after_update_equity", die_at_call=1)
    with pytest.raises(Killed):
        again.runner.start()
    disarm()

    third = switch_world(tmp_path / "live")
    third.runner.start()
    recovered = daily_report(tmp_path / "live" / "state", DAY)["funding"]
    assert recovered["paid"] == reference["paid"], "the paid split moved"
    assert recovered["received"] == reference["received"], "the received split moved"
    assert recovered["settlement_minutes"] == reference["settlement_minutes"]
    assert recovered["net"] == reference["net"], "the day's net funding moved"
    assert (
        recovered["records_of_kind_FUNDING"] == reference["records_of_kind_FUNDING"]
    ), "the re-evidenced record is the day's one FUNDING record, no more"


@pytest.mark.parametrize("point", ["after_ledger_save", "after_update_equity"])
def test_funding_recovered_after_midnight_matches_the_booking_day(
    tmp_path, monkeypatch, point
):
    live = tmp_path / "live"
    reference = tmp_path / "control"
    flattened_under_the_switch(live)
    twin_of(live, reference)
    control = switch_world(reference)
    assert control.runner.start() is RunnerState.HALT

    booking = switch_world(live)
    disarm = arm(monkeypatch, booking.runner, point)
    with pytest.raises(Killed):
        booking.runner.start()
    disarm()
    booking.runner.log.close()

    restarted = switch_world(live)
    assert restarted.runner.start(now_ns=m(1440) * 1_000_000) is RunnerState.HALT
    assert restarted.runner.halt_reason == control.runner.halt_reason
    assert_one_truthful_record(live, restarted.records(), funding_block(control.records())[0])
    assert_stores_match(live, reference)
    for day in (DAY, NEXT_DAY):
        assert (
            daily_report(restarted.state_dir, day)["funding"]
            == daily_report(control.state_dir, day)["funding"]
        )
    assert verify_log(restarted.runner.log.log_dir).ok
    assert (restarted.runner.log.log_dir / f"{NEXT_DAY}.ndjson").is_file()


@pytest.mark.parametrize(("offset", "booking_day"), [(-1, DAY), (0, NEXT_DAY)])
def test_zero_flow_funding_recovery_uses_the_original_utc_day(
    tmp_path, monkeypatch, offset, booking_day
):
    live = tmp_path / "live"
    reference = tmp_path / "control"
    flattened_under_the_switch(live)
    twin_of(live, reference)
    at_midnight = m(1440) * 1_000_000

    def zero_rate_world(where):
        harness = funding_world(where, through=DUE + 2, start=False)
        settle_off_schedule(harness, "0", 0)
        return harness

    control = zero_rate_world(reference)
    assert control.runner.start(now_ns=at_midnight + offset) is RunnerState.HALT
    expected = funding_block(control.records())[0]
    assert expected["direction"] == "none"
    assert control.runner.risk.state.day == booking_day

    booking = zero_rate_world(live)
    disarm = arm(monkeypatch, booking.runner, "after_ledger_save")
    with pytest.raises(Killed):
        booking.runner.start(now_ns=at_midnight + offset)
    disarm()
    booking.runner.log.close()
    before = stores(live)
    assert before["risk"]["day"] == DAY
    assert before["risk"]["equity"] == float(before["carry_ledger"]["last_equity"])

    restarted = zero_rate_world(live)
    assert restarted.runner.start(now_ns=m(1441) * 1_000_000) is RunnerState.HALT
    assert restarted.runner.halt_reason == control.runner.halt_reason
    assert_stores_match(live, reference)
    assert funding_block(restarted.records()) == [expected]
    for day in (DAY, NEXT_DAY):
        assert (
            daily_report(restarted.state_dir, day)["funding"]
            == daily_report(control.state_dir, day)["funding"]
        )
    assert verify_log(restarted.runner.log.log_dir).ok


@pytest.mark.parametrize("commit_record", [False, True])
@pytest.mark.parametrize("booking_point", ["at_append", "after_ledger_save"])
def test_a_second_death_inside_funding_recovery_is_idempotent(
    tmp_path, monkeypatch, commit_record, booking_point
):
    live = tmp_path / "live"
    reference = tmp_path / "control"
    # This leaves the asymmetric-close SELF_CHECK path in charge of recovery.
    dead_between_touch_and_flatten(live)
    twin_of(live, reference)
    control = recovery_world(reference)
    assert control.runner.start() is RunnerState.HALT

    booking = recovery_world(live)
    disarm = arm(monkeypatch, booking.runner, booking_point, die_at_call=2)
    with pytest.raises(Killed):
        booking.runner.start()
    disarm()
    booking.runner.log.close()

    retry = recovery_world(live)
    append = retry.runner._append

    def die_during_recovery(kind, minute_ns, payload):
        if kind is RecordKind.FUNDING:
            if commit_record:
                append(kind, minute_ns, payload)
            raise Killed
        return append(kind, minute_ns, payload)

    monkeypatch.setattr(retry.runner, "_append", die_during_recovery)
    with pytest.raises(Killed):
        retry.runner.start()
    retry.runner.log.close()
    assert len(funding_block(retry.records())) == int(commit_record)

    restarted = recovery_world(live)
    assert restarted.runner.start() is RunnerState.HALT
    assert "asymmetric_close" in restarted.runner.halt_reason
    assert_one_truthful_record(live, restarted.records(), funding_block(control.records())[0])
    assert_stores_match(live, reference)
    assert (
        daily_report(restarted.state_dir, DAY)["funding"]
        == daily_report(control.state_dir, DAY)["funding"]
    )
    assert verify_log(restarted.runner.log.log_dir).ok


def test_funding_recovery_preserves_a_risk_file_with_a_different_equity_hash(
    tmp_path, monkeypatch
):
    live = tmp_path / "live"
    flattened_under_the_switch(live)
    booking = switch_world(live)
    disarm = arm(monkeypatch, booking.runner, "after_ledger_save")
    with pytest.raises(Killed):
        booking.runner.start()
    disarm()
    booking.runner.log.close()

    risk_file = booking.state_dir / "risk.json"
    snapshot = json.loads(risk_file.read_text(encoding="utf-8"))
    snapshot["equity"] -= 1
    risk_file.write_text(json.dumps(snapshot), encoding="utf-8")
    unverified = risk_file.read_bytes()

    restarted = switch_world(live)
    assert restarted.runner.start() is RunnerState.HALT
    assert not funding_block(restarted.records())
    assert risk_file.read_bytes() == unverified
    assert stores(live)["carry_ledger"]["funding_evidence"]["instant_ns"] == STAMP_NS


def test_funding_retry_requires_the_full_risk_mark_after_a_second_death(tmp_path, monkeypatch):
    live = tmp_path / "live"
    booking = funding_world(live, through=DUE + 2)
    booking.runner.catch_up(now_ms=m(DUE - 1))
    arm(monkeypatch, booking.runner, "at_append")
    with pytest.raises(Killed):
        booking.tick(m(DUE))
    booking.runner.log.close()

    retry = funding_world(live, through=DUE + 2, start=False)
    append = retry.runner._append

    def die_before_append(kind, minute_ns, payload):
        if kind is RecordKind.FUNDING:
            raise Killed
        return append(kind, minute_ns, payload)

    monkeypatch.setattr(retry.runner, "_append", die_before_append)
    with pytest.raises(Killed):
        retry.runner.start(now_ns=m(DUE + 1) * 1_000_000)
    retry.runner.log.close()
    reference = tmp_path / "control"
    twin_of(live, reference)
    control = funding_world(reference, through=DUE + 2, start=False)
    control.runner.start(now_ns=m(DUE + 1) * 1_000_000)
    assert len(funding_block(control.records())) == 1

    risk_file = retry.state_dir / "risk.json"
    snapshot = json.loads(risk_file.read_text(encoding="utf-8"))
    assert snapshot["equity"] == float(stores(live)["carry_ledger"]["last_equity"])
    snapshot["peak_equity"] += 1
    risk_file.write_text(json.dumps(snapshot), encoding="utf-8")
    unverified = risk_file.read_bytes()

    restarted = funding_world(live, through=DUE + 2, start=False)
    assert restarted.runner.start(now_ns=m(DUE + 1) * 1_000_000) is RunnerState.HALT
    assert not funding_block(restarted.records())
    assert risk_file.read_bytes() == unverified
    assert stores(live)["carry_ledger"]["funding_evidence"]["instant_ns"] == STAMP_NS


@pytest.mark.parametrize("adjust_peak", [False, True])
def test_funding_retries_after_a_mark_crosses_a_limit_under_an_emergency_halt(
    tmp_path, monkeypatch, adjust_peak
):
    live = tmp_path / "live"
    config = campaign_config(live / "state", limits={"max_drawdown_pct": 0.00052})

    def paying_world():
        harness = funding_world(live, through=DUE + 2, config=config, start=False)
        settle_off_schedule(harness, PAY, 0)
        return harness

    booking = paying_world()
    assert booking.runner.start() is RunnerState.READY
    booking.runner.catch_up(now_ms=m(DUE - 1))
    append = booking.runner._append

    def fail_after_append(kind, minute_ns, payload):
        written = append(kind, minute_ns, payload)
        if kind is RecordKind.FUNDING:
            raise PersistenceFailure("decision_log", "append", "ENOSPC")
        return written

    monkeypatch.setattr(booking.runner, "_append", fail_after_append)
    with pytest.raises(PersistenceFailure) as failure:
        booking.tick(m(DUE))
    assert booking.runner.record_persistence_failure(failure.value, command="run")
    booking.runner.log.close()

    halted = paying_world()
    assert halted.runner.start() is RunnerState.HALT
    reason = halted.runner.halt_reason
    assert reason.startswith("persistence_failure:")
    halted.runner.resolve_emergency("checked the failed append and the booked settlement")
    halted.runner.log.close()

    retry = paying_world()

    def die_before_slot_retirement():
        assert retry.runner.position.ledger.state.funding_evidence is None
        raise Killed

    monkeypatch.setattr(retry.runner, "_save_ledger", die_before_slot_retirement)
    with pytest.raises(Killed):
        retry.runner.start()
    retry.runner.log.close()
    saved = stores(live)
    assert saved["carry_ledger"]["funding_evidence"]["instant_ns"] == STAMP_NS
    equity = float(saved["carry_ledger"]["last_equity"])
    assert saved["risk"]["equity"] == equity
    assert 1 - equity / saved["risk"]["peak_equity"] > config.limits.max_drawdown_pct
    assert saved["risk"]["halt_reason"] == reason

    if adjust_peak:
        risk_file = retry.state_dir / "risk.json"
        changed = saved["risk"]
        changed["peak_equity"] += 1
        risk_file.write_text(json.dumps(changed), encoding="utf-8")

    final = paying_world()
    assert final.runner.start() is RunnerState.HALT
    assert len(funding_block(final.records())) == 1
    assert verify_log(final.runner.log.log_dir).ok
    if adjust_peak:
        assert "funding_evidence_unverifiable" in final.runner.halt_reason
        assert stores(live)["carry_ledger"]["funding_evidence"]["instant_ns"] == STAMP_NS
    else:
        assert final.runner.halt_reason == reason
        assert final.runner.risk.state.equity == equity
        assert stores(live)["carry_ledger"]["funding_evidence"] is None
    final.runner.log.close()


@pytest.mark.parametrize(
    ("failure_role", "interrupt_after_record"),
    [("decision_log", False), ("decision_log", True), ("runner_state", False)],
)
def test_unrecorded_funding_survives_a_persistence_failure_during_recovery(
    tmp_path, monkeypatch, failure_role, interrupt_after_record
):
    live = tmp_path / "live"
    booking = funding_world(live, through=DUE + 2)
    booking.runner.catch_up(now_ms=m(DUE - 1))
    append_booking = booking.runner._append

    def stop_booking(kind, minute_ns, payload):
        if kind is RecordKind.FUNDING:
            raise Killed
        return append_booking(kind, minute_ns, payload)

    monkeypatch.setattr(booking.runner, "_append", stop_booking)
    with pytest.raises(Killed):
        booking.tick(m(DUE))
    booking.runner.log.close()

    recovering = funding_world(live, through=DUE + 2, start=False)
    append_recovery = recovering.runner._append

    def fail_recovery_append(kind, minute_ns, payload):
        if kind is RecordKind.FUNDING:
            raise PersistenceFailure(failure_role, "append", "ENOSPC")
        return append_recovery(kind, minute_ns, payload)

    monkeypatch.setattr(recovering.runner, "_append", fail_recovery_append)
    with pytest.raises(PersistenceFailure) as failure:
        recovering.runner.start()
    assert recovering.runner.record_persistence_failure(failure.value, command="run")
    recovering.runner.log.close()
    assert funding_block(recovering.records()) == []
    booked = stores(live)["carry_ledger"]
    amount = float(booked["last_equity"])
    assert booked["funding_evidence"]["instant_ns"] == STAMP_NS
    assert stores(live)["risk"]["equity"] == amount

    halted = funding_world(live, through=DUE + 2, start=False)
    assert halted.runner.start() is RunnerState.HALT
    halt_reason = halted.runner.halt_reason
    assert halt_reason.startswith("persistence_failure:")
    halted.runner.resolve_emergency("checked the interrupted funding recovery")
    halted.runner.log.close()

    if failure_role != "decision_log":
        refused = funding_world(live, through=DUE + 2, start=False)
        assert refused.runner.start() is RunnerState.HALT
        assert refused.runner.halt_reason.startswith("funding_evidence_unverifiable:")
        assert refused.runner.risk.state.halt_reason == halt_reason
        assert funding_block(refused.records()) == []
        assert stores(live)["carry_ledger"] == booked
        refused.runner.log.close()
        return

    if interrupt_after_record:
        interrupted = funding_world(live, through=DUE + 2, start=False)
        append = interrupted.runner._append

        def stop_after_append(kind, minute_ns, payload):
            recorded = append(kind, minute_ns, payload)
            if kind is RecordKind.FUNDING:
                raise Killed
            return recorded

        monkeypatch.setattr(interrupted.runner, "_append", stop_after_append)
        with pytest.raises(Killed):
            interrupted.runner.start()
        interrupted.runner.log.close()
        assert len(funding_block(interrupted.records())) == 1
        assert stores(live)["carry_ledger"] == booked

    for _ in range(2):
        final = funding_world(live, through=DUE + 2, start=False)
        assert final.runner.start() is RunnerState.HALT
        assert final.runner.halt_reason == halt_reason
        assert final.runner.risk.state.equity == amount
        assert len(funding_block(final.records())) == 1
        expected_ledger = {**booked, "funding_evidence": None}
        assert stores(live)["carry_ledger"] == expected_ledger
        assert verify_log(final.runner.log.log_dir).ok
        final.runner.log.close()


def test_funding_recovery_checks_the_mark_before_refreshing_the_switch(tmp_path, monkeypatch):
    live = tmp_path / "live"
    flattened_under_the_switch(live)

    def zero_rate_world():
        harness = funding_world(live, through=DUE + 2, start=False)
        settle_off_schedule(harness, "0", 0)
        return harness

    booking = zero_rate_world()
    arm(monkeypatch, booking.runner, "at_append")
    with pytest.raises(Killed):
        booking.runner.start()
    booking.runner.log.close()
    before = stores(live)
    mark = before["carry_ledger"]["funding_evidence"]["risk_mark"]
    assert mark["before_hash"] == mark["after_hash"]
    (booking.state_dir / "KILL_SWITCH").unlink()

    recovered = zero_rate_world()
    assert recovered.runner.start() is RunnerState.HALT
    assert recovered.runner.halt_reason == "kill_switch"
    assert len(funding_block(recovered.records())) == 1
    assert stores(live)["carry_ledger"]["funding_evidence"] is None
    assert not recovered.runner.risk.state.kill_switch
    recovered.runner.log.close()

    retry = zero_rate_world()
    assert retry.runner.start() is RunnerState.HALT
    assert len(funding_block(retry.records())) == 1


@pytest.mark.parametrize("quantity", ["oops", "NaN", "0", "1E+999999"])
def test_funding_recovery_refuses_a_malformed_quantity(tmp_path, monkeypatch, quantity):
    live = tmp_path / "live"
    flattened_under_the_switch(live)
    booking = switch_world(live)
    disarm = arm(monkeypatch, booking.runner, "after_ledger_save")
    with pytest.raises(Killed):
        booking.runner.start()
    disarm()
    booking.runner.log.close()

    ledger_file = booking.state_dir / "carry_ledger.json"
    saved = json.loads(ledger_file.read_text(encoding="utf-8"))
    saved["funding_evidence"]["quantity"] = quantity
    ledger_file.write_text(json.dumps(saved), encoding="utf-8")
    unverified = ledger_file.read_bytes()

    restarted = switch_world(live)
    assert restarted.runner.start() is RunnerState.HALT
    assert "funding_evidence" in restarted.runner.halt_reason
    assert not funding_block(restarted.records())
    assert ledger_file.read_bytes() == unverified


@pytest.mark.parametrize(
    ("restart_after_midnight", "contradictory_proof"),
    [(False, False), (True, False), (False, True)],
)
def test_committed_funding_keeps_its_pending_equity_mark_across_restarts(
    tmp_path, monkeypatch, restart_after_midnight, contradictory_proof
):
    live = tmp_path / "live"
    booking = funding_world(live, through=DUE + 2)
    booking.runner.catch_up(now_ms=m(DUE - 1))
    append = booking.runner._append

    def die_after_commit(kind, minute_ns, payload):
        result = append(kind, minute_ns, payload)
        if kind is RecordKind.FUNDING:
            raise Killed
        return result

    monkeypatch.setattr(booking.runner, "_append", die_after_commit)
    with pytest.raises(Killed):
        booking.tick(m(DUE))
    booking.runner.log.close()
    before = stores(live)
    assert before["carry_ledger"]["funding_evidence"]["instant_ns"] == STAMP_NS
    expected_equity = float(before["carry_ledger"]["last_equity"])
    assert before["risk"]["equity"] != expected_equity
    assert len(funding_block(booking.records())) == 1

    if contradictory_proof:
        ledger_file = booking.state_dir / "carry_ledger.json"
        saved = before["carry_ledger"]
        mark = saved["funding_evidence"]["risk_mark"]
        assert mark["before_hash"] != mark["after_hash"]
        mark["after_hash"] = mark["before_hash"]
        ledger_file.write_text(json.dumps(saved), encoding="utf-8")
        unverified = ledger_file.read_bytes()

        rejected = funding_world(live, through=DUE + 2, start=False)
        assert rejected.runner.start() is RunnerState.HALT
        assert "funding_evidence_unverifiable" in rejected.runner.halt_reason
        assert ledger_file.read_bytes() == unverified
        assert rejected.runner.risk.state.equity == before["risk"]["equity"]
        assert len(funding_block(rejected.records())) == 1
        return

    for _ in range(2):
        restarted = funding_world(live, through=DUE + 2, start=False)
        now_ns = m(1440) * 1_000_000 if restart_after_midnight else None
        assert (
            restarted.runner.start(now_ns=now_ns) is RunnerState.READY
        ), restarted.runner.halt_reason
        assert not restarted.runner.risk.continuity_disputed
        assert restarted.runner.risk.state.equity == expected_equity
        assert restarted.runner.risk.state.day == DAY
        assert len(funding_block(restarted.records())) == 1
        assert verify_log(restarted.runner.log.log_dir).ok
        restarted.runner.shutdown("restart without processing another minute")
