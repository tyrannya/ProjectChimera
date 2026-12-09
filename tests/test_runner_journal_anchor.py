"""Restart must preserve the identity of the committed decision journal."""

from __future__ import annotations

import json

import pytest

from chimera.demo.decision_log import RecordKind, verify_log
from chimera.demo.runner import RecoveryCause, RunnerError, RunnerState
from tests.demo_harness import DAY, NEXT_DAY, build, campaign_config


def _journal(harness):
    return harness.state_dir / "decision_log"


def _persisted_files(harness):
    return {
        path.relative_to(harness.state_dir): path.read_bytes()
        for path in harness.state_dir.rglob("*")
        if path.is_file()
    }


@pytest.mark.parametrize("damage", ["deleted-tail", "torn-tail", "foreign-anchor"])
def test_restart_refuses_a_saved_anchor_outside_the_verified_prefix(tmp_path, damage):
    harness = build(tmp_path)
    harness.run(3)
    state = harness.runner.state_path
    anchor = json.loads(state.read_bytes())["last_record_hash"]
    journal = _journal(harness)
    day = next(journal.glob("*.ndjson"))
    lines = day.read_bytes().splitlines(keepends=True)
    if damage == "foreign-anchor":
        document = json.loads(state.read_bytes())
        anchor = "sha256:" + "a" * 64
        document["last_record_hash"] = anchor
        state.write_text(json.dumps(document), encoding="utf-8")
    else:
        damaged = b"".join(lines[:-1])
        if damage == "torn-tail":
            damaged += lines[-1][: len(lines[-1]) // 2]
        day.write_bytes(damaged)
    assert verify_log(journal).is_forged is False
    assert verify_log(journal, expected_last_hash=anchor).is_tail_disagreement
    before = _persisted_files(harness)

    for _ in range(2):
        restarted = build(tmp_path, config=harness.runner.config, start=False).runner
        assert restarted.start() is RunnerState.HALT
        assert "journal_anchor_mismatch" in restarted.halt_reason
        assert _persisted_files(harness) == before


@pytest.mark.parametrize("remove_file", [True, False])
def test_restart_refuses_an_unanchored_state_with_completed_minutes(tmp_path, remove_file):
    harness = build(tmp_path)
    harness.run(3)
    assert any(row["kind"] == RecordKind.DECISION.value for row in harness.records())
    assert verify_log(_journal(harness)).ok
    state = harness.runner.state_path
    if remove_file:
        state.unlink()
    else:
        document = json.loads(state.read_bytes())
        del document["last_record_hash"]
        state.write_text(json.dumps(document), encoding="utf-8")
    before = _persisted_files(harness)

    for _ in range(2):
        restarted = build(tmp_path, config=harness.runner.config, start=False).runner
        assert restarted.start() is RunnerState.HALT
        assert "runner_state_unanchored" in restarted.halt_reason
        with pytest.raises(RunnerError, match="unavailable before start"):
            restarted.catch_up(now_ms=harness.first_minute_ms() + 120_000)
        assert _persisted_files(harness) == before


def test_restart_accepts_a_saved_anchor_several_records_and_a_day_behind(tmp_path):
    days = (DAY, NEXT_DAY)
    harness = build(tmp_path, days=days)
    last_minute = harness.first_minute_ms() + 1439 * 60_000
    harness.run(1, start=last_minute)
    checkpoint = harness.runner.state_path.read_bytes()
    known_count = len(harness.records())
    harness.run(2, start=last_minute + 60_000)
    committed = harness.records()
    assert len(committed) - known_count >= 2
    assert len(tuple(_journal(harness).glob("*.ndjson"))) == 2
    harness.runner.state_path.write_bytes(checkpoint)

    restarted = build(tmp_path, config=harness.runner.config, days=days)
    assert restarted.runner.state is RunnerState.READY
    assert restarted.runner.cursor.last_minute_processed == last_minute + 120_000
    assert restarted.runner.catch_up(now_ms=last_minute + 120_000) == []
    records = restarted.records()
    assert records[: len(committed)] == committed
    notes = [row["recovery"] for row in records[len(committed) :] if "recovery" in row]
    assert [row["cause"] for row in notes] == [RecoveryCause.LOG_AHEAD_OF_STATE.value]
    assert notes[0]["evidence_excluded_minute"] is None


def test_restart_before_first_state_save_with_only_startup_records(tmp_path, monkeypatch):
    class ProcessStopped(BaseException):
        pass

    def stop_before_save():
        raise ProcessStopped

    initial = build(tmp_path, start=False)
    monkeypatch.setattr(initial.runner, "save_state", stop_before_save)
    with pytest.raises(ProcessStopped):
        initial.runner.start()
    assert not initial.runner.state_path.exists()
    assert [row["kind"] for row in initial.records()] == [RecordKind.STARTUP.value]

    restarted = build(tmp_path, config=initial.runner.config)
    assert restarted.runner.state is RunnerState.READY
    assert restarted.runner.state_path.is_file()


@pytest.mark.parametrize("interrupted_kind", [RecordKind.STARTUP, RecordKind.RECOVERY])
@pytest.mark.parametrize("torn_retry", [False, True])
def test_retry_of_an_interrupted_recovery_adopts_completed_minutes(
    tmp_path, monkeypatch, interrupted_kind, torn_retry
):
    class ProcessStopped(BaseException):
        pass

    days = (DAY, NEXT_DAY)
    harness = build(tmp_path, days=days)
    last_minute = harness.first_minute_ms() + 1439 * 60_000
    harness.run(1, start=last_minute)
    state = harness.runner.state_path
    checkpoint = state.read_bytes()
    harness.run(2, start=last_minute + 60_000)
    committed = harness.records()
    harness.runner.log.close()
    state.write_bytes(checkpoint)

    retry = build(tmp_path, config=harness.runner.config, days=days, start=False)
    append = retry.runner._append

    def interrupt_after_append(kind, minute_ns, payload):
        record_hash = append(kind, minute_ns, payload)
        if kind is interrupted_kind:
            raise ProcessStopped
        return record_hash

    monkeypatch.setattr(retry.runner, "_append", interrupt_after_append)
    with pytest.raises(ProcessStopped):
        retry.runner.start()
    assert state.read_bytes() == checkpoint
    retry.runner.log.close()
    if torn_retry:
        day = sorted(_journal(retry).glob("*.ndjson"))[-1]
        with day.open("ab") as handle:
            handle.write(b'{"kind":"STARTUP"')

    restarted = build(tmp_path, config=harness.runner.config, days=days)
    assert restarted.runner.state is RunnerState.READY
    final = last_minute + 120_000
    adopted = restarted.runner.cursor.last_minute_processed
    assert restarted.runner.catch_up(now_ms=final) == []
    assert adopted == final
    actual = restarted.records()
    expected_decisions = [row for row in committed if row["kind"] == "DECISION"]
    assert [row for row in actual if row["kind"] == "DECISION"] == expected_decisions
    last_recovery = [row["recovery"] for row in actual if "recovery" in row][-1]
    assert last_recovery["evidence_excluded_minute"] not in {
        row["minute"] for row in expected_decisions
    }


def test_restart_after_flatten_does_not_repeat_committed_decisions(tmp_path):
    harness = build(tmp_path)
    first = harness.first_minute_ms()
    harness.run(1, start=first)
    state = harness.runner.state_path
    checkpoint = state.read_bytes()
    harness.run(2, start=first + 60_000)
    harness.runner.flatten("synthetic operator close after committed decisions")
    committed = harness.records()
    harness.runner.log.close()
    state.write_bytes(checkpoint)

    restarted = build(tmp_path, config=harness.runner.config)
    assert restarted.runner.state is RunnerState.READY
    assert restarted.runner.cursor.last_minute_processed == first + 120_000
    assert restarted.runner.catch_up(now_ms=first + 120_000) == []
    assert restarted.runner.position.leg("spot").is_flat
    assert restarted.runner.position.leg("perp").is_flat
    assert restarted.records()[: len(committed)] == committed


def test_reconciliation_in_a_lagging_suffix_keeps_its_schedule(tmp_path):
    config = campaign_config(tmp_path / "state", runner={"reconcile_every_minutes": 3})
    harness = build(tmp_path, config=config)
    first = harness.first_minute_ms()
    harness.run(1, start=first)
    state = harness.runner.state_path
    checkpoint = state.read_bytes()
    harness.run(4, start=first + 60_000)
    scheduled = [row for row in harness.records() if row["kind"] == "RECONCILIATION"]
    assert harness.records()[-1]["kind"] == "DECISION"
    assert harness.runner.last_reconcile_minute_ms == first + 180_000
    harness.runner.log.close()
    state.write_bytes(checkpoint)

    restarted = build(tmp_path, config=config)
    assert restarted.runner.state is RunnerState.READY
    assert restarted.runner.last_reconcile_minute_ms == first + 180_000
    restarted.run(1, start=first + 300_000)
    assert [row for row in restarted.records() if row["kind"] == "RECONCILIATION"] == scheduled
    restarted.run(1, start=first + 360_000)
    reconciliations = [row for row in restarted.records() if row["kind"] == "RECONCILIATION"]
    assert reconciliations[:-1] == scheduled
    assert reconciliations[-1]["reconciliation"]["trigger"] == "periodic"
