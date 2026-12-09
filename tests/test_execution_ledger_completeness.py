"""Futures-state V1 has always written complete accounting accumulators."""

import json
from decimal import Decimal

import pytest

from chimera.demo.runner import RunnerState
from chimera.futures.store import FuturesStore, LoadOutcome
from tests.demo_harness import build


@pytest.mark.parametrize(
    "field",
    [
        "ledger",
        "trading_fees",
        "funding_paid",
        "funding_received",
        "realised_pnl",
        "turnover",
        "applied_funding",
    ],
)
def test_truncated_v1_futures_accounting_is_unreadable(tmp_path, field):
    path = tmp_path / "store.json"
    store = FuturesStore.open(path)
    store.save()
    assert FuturesStore.open(path).outcome is LoadOutcome.LOADED
    document = json.loads(path.read_bytes())
    if field == "ledger":
        del document["ledger"]
    else:
        del document["ledger"][field]
    damaged = json.dumps(document).encode()
    path.write_bytes(damaged)

    assert FuturesStore.open(path).outcome is LoadOutcome.UNREADABLE
    assert path.read_bytes() == damaged


def test_restart_refuses_missing_realised_loss_before_next_decision(tmp_path):
    harness = build(tmp_path)
    harness.run(6)
    harness.runner.flatten("synthetic execution-store recovery witness")
    harness.runner.log.close()
    store = harness.state_dir / "perp_store.json"
    document = json.loads(store.read_bytes())
    accounted_loss = Decimal(document["ledger"].pop("realised_pnl"))
    assert accounted_loss < 0
    damaged = json.dumps(document).encode()
    store.write_bytes(damaged)
    cash = harness.runner.position.ledger.state.free_cash

    resumed = build(tmp_path, config=harness.runner.config, start=False)
    assert resumed.runner.start() is RunnerState.HALT
    assert resumed.runner.halt_reason == "dispute: store unreadable"
    assert resumed.runner.position.ledger.disputed == "perp_store_unreadable"
    assert resumed.runner.position.ledger.state.free_cash == cash
    assert store.read_bytes() == damaged
