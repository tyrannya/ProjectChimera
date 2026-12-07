.DEFAULT_GOAL := help
DEMO_CONFIG ?= conf/demo/pvc1.json
DEMO_STATE_DIR ?= state/demo
DEMO_DAYS ?=
# One UTC day, YYYY-MM-DD, for `demo-report`. No default: a report of "today"
# would silently change what the target produced from one run to the next, and
# an operator filing a day's evidence has to name the day.
DEMO_DAY ?=
# Where `demo-replay-parity` verdicts are kept, one <day>.json per day, for
# `demo-report` to quote. Section 13 of docs/demo_runbook.md writes them here.
DEMO_PARITY_DIR ?= $(DEMO_STATE_DIR)/parity

.PHONY: help setup lint format test smoke sample backfill features \
	verify-research-snapshot verify-research-state train research experiment walkforward \
	multiclock-acquire verify-multiclock-snapshot \
	wf-diagnostics benchmark benchmark-compare \
	p2b-cell p2b-btc p2b-compare p2b-ablation p2b-regimes \
	p2c-cell p2c-btc p2c-compare freeze-evidence \
	trade-plan trade-probe trade-snapshot verify-trade-snapshot \
	p3-cell p3-btc p3-compare \
	futures-dry-run futures-dry-run-verify \
	p5-cell p5-btc p5-compare p5-decide \
	p6-clock p6-btc p6-decide p6ext-btc p6ext-decide \
	p7-mode p7-btc p7-decide \
	paper-smoke \
	recorder-preflight recorder-run recorder-status recorder-acceptance \
	demo-run demo-status demo-replay-parity demo-report demo-soak-drill \
	derivatives-plan derivatives-probe derivatives-snapshot \
	verify-derivatives-snapshot p4-status p4-cell p4-btc p4-compare \
        infer dry-run docker-build docker-up docker-down docker-logs check clean

PYTHON  ?= python
EXCHANGE ?= binance
PAIR     ?= BTC/USDT
TIMEFRAME ?= 1h
START    ?= 2023-01-01
PAIR_SAFE = $(subst /,_,$(PAIR))
CANDLES  ?= data/raw/$(EXCHANGE)/$(PAIR_SAFE)_$(TIMEFRAME).parquet
DATASET  ?= data/datasets/$(EXCHANGE)_$(PAIR_SAFE)_$(TIMEFRAME).parquet
MODELS   ?= artifacts/models
# Committed research contract the research targets run under. A selector, not a
# boundary: only ids under nn/research_contracts/ are accepted, and a new
# research generation is a new contract file.
CONTRACT ?= btc-usdt-1h-gen1
# Where the prospective recorder writes. The contract's storage root is
# resolved under this, so the data lands in $(RECORDER_BASE_DIR)/prospective/gen3/.
# Under data/, which .gitignore excludes: everything recorded before a
# committed prospective_from is engineering data and must not be committed.
RECORDER_BASE_DIR ?= data
# The runner and replay read the contract's resolved root. Override this for
# an existing recorder tree supplied independently of the recorder targets.
DEMO_RECORDER_ROOT ?= $(RECORDER_BASE_DIR)/prospective/gen3
# Seconds the bounded acceptance run records for. The adopted PR-05
# acceptance criterion is a 60-minute run against the real public endpoints.
RECORDER_SECONDS ?= 3600
# Where tools.acquire_multiclock_source caches the Binance monthly archives.
MULTICLOCK_ARCHIVE_DIR ?= data/archives/binance_spot_btcusdt_1m
EPOCHS   ?= 30
# Run seed for the P2a benchmark; the checkpoint runs 42, 142, 242, 342, 442.
SEED     ?= 42
SEQ_LEN  ?= 64
STRATEGY ?= NNPredictorStrategy
MODE     ?= test

help:  ## Show this help
	@echo "ProjectChimera — dry-run research platform"
	@echo ""
	@grep -E '^[a-zA-Z0-9_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'
	@echo ""
	@echo "Common variables: EXCHANGE=$(EXCHANGE) PAIR=$(PAIR) TIMEFRAME=$(TIMEFRAME)"
	@echo "                  EPOCHS=$(EPOCHS) SEQ_LEN=$(SEQ_LEN) MODE=$(MODE)"
	@echo "                  CONTRACT=$(CONTRACT)"
	@echo ""
	@echo "LIVE TRADING IS OFF. See README 'Live trading protection'."

setup:  ## Install everything and the pre-commit hooks
	$(PYTHON) -m pip install --upgrade pip setuptools wheel
	$(PYTHON) -m pip install -e ".[all]"
	pre-commit install

lint:  ## Run all pre-commit hooks over the repository
	$(PYTHON) -m pre_commit run --all-files

format:  ## Auto-format with black
	black chimera nn strategies tools tests

test:  ## Run the test suite
	$(PYTHON) -m pytest

smoke:  ## End-to-end smoke: data -> features -> training -> service -> risk
	$(PYTHON) -m tools.smoke

check: ## Everything the Definition of Done requires
	$(PYTHON) -m compileall -q .
	$(PYTHON) -m tools.verify_research_snapshot
	$(PYTHON) -m tools.verify_multiclock_snapshot
	$(PYTHON) -m tools.verify_trade_snapshot
	$(PYTHON) -m tools.verify_research_state
	$(PYTHON) -m tools.futures_dry_run --verify $(FUTURES_DRY_RUN_DIR)
	$(PYTHON) -m pytest
	$(PYTHON) -m pre_commit run --all-files
	docker compose config --quiet
	@echo "All acceptance checks passed."

sample:  ## Generate synthetic candles (no network needed)
	$(PYTHON) -m tools.make_sample_data --rows 5000 --out data/raw/synthetic/SYNTH_USDT_1h.parquet

backfill:  ## Download candles. Args: EXCHANGE PAIR TIMEFRAME START
	$(PYTHON) -m tools.backfill --exchange $(EXCHANGE) --pair $(PAIR) \
		--timeframe $(TIMEFRAME) --start $(START)

features:  ## Build a training dataset from downloaded candles
	$(PYTHON) -m tools.build_features --candles $(CANDLES) --out $(DATASET) \
		--exchange $(EXCHANGE) --pair $(PAIR) --timeframe $(TIMEFRAME)

verify-research-snapshot:  ## Check the committed research snapshot: hashes, seal, coverage
	$(PYTHON) -m tools.verify_research_snapshot

verify-research-state:  ## Check the front-door documents against the committed evidence
	$(PYTHON) -m tools.verify_research_state

p6-clock:  ## P6: one clock's three specialists. Args: CLOCK
	$(PYTHON) -m nn.p6 --clock $(CLOCK) --out-root artifacts/benchmark

p6-btc:  ## P6: every clock, five specialists times three families
	$(PYTHON) -m nn.p6 --all --out-root artifacts/benchmark

p6-decide:  ## P6: apply the frozen viability gate to the fifteen cells
	$(PYTHON) -m nn.p6_decision --runs artifacts/benchmark/btc_p6_1m_* \
		artifacts/benchmark/btc_p6_5m_* artifacts/benchmark/btc_p6_15m_* \
		artifacts/benchmark/btc_p6_30m_* artifacts/benchmark/btc_p6_1h_* \
		--out artifacts/benchmark/btc_p6_decision

p6ext-btc:  ## P6-EXT: the same design on the two swing clocks, 4h and 1d
	$(PYTHON) -m nn.p6 --registration p6ext --all --out-root artifacts/benchmark

p6ext-decide:  ## P6-EXT: apply the frozen viability gate to the six cells
	$(PYTHON) -m nn.p6_decision --registration p6ext \
		--runs artifacts/benchmark/btc_p6ext_4h_* artifacts/benchmark/btc_p6ext_1d_* \
		--out artifacts/benchmark/btc_p6ext_decision

p7-mode:  ## P7: one trading mode's consensus and its components. Args: MODE
	$(PYTHON) -m nn.p7 --mode $(MODE) --out-root artifacts/benchmark

p7-btc:  ## P7: both trading modes over the frozen P6 specialists
	$(PYTHON) -m nn.p7 --all --out-root artifacts/benchmark

p7-decide:  ## P7: apply the frozen decision rule to both modes
	$(PYTHON) -m nn.p7_decision --runs artifacts/benchmark/btc_p7_scalping \
		artifacts/benchmark/btc_p7_day_trading --out artifacts/benchmark/btc_p7_decision

paper-smoke:  ## Engineering smoke of Pythia -> mode -> Aegis -> Hermes -> dry-run venue
	$(PYTHON) -m tools.paper_run --smoke --bars 2000 --out artifacts/paper_smoke

recorder-preflight:  ## Can this network receive every stream acceptance needs? No recorder code
	$(PYTHON) -m tools.recorder_preflight

demo-replay-parity:  ## Section 10: replay the recorded minutes and compare the logs. Args: DEMO_DAYS="YYYY-MM-DD ..."
	$(PYTHON) -m tools.replay_parity --config $(DEMO_CONFIG) --root $(DEMO_RECORDER_ROOT) \
		--live-log $(DEMO_STATE_DIR)/decision_log --days $(DEMO_DAYS)

demo-run:  ## Run the demo runner as a service until Ctrl-C (dry-run venue; no live route)
	$(PYTHON) -m tools.demo_run --config $(DEMO_CONFIG) --root $(DEMO_RECORDER_ROOT) run

demo-status:  ## Print the demo runner's state as JSON
	$(PYTHON) -m tools.demo_run --config $(DEMO_CONFIG) --root $(DEMO_RECORDER_ROOT) status

demo-report:  ## Section 11.4's daily operational report. Args: DEMO_DAY=YYYY-MM-DD
	$(PYTHON) -m tools.demo_report --config $(DEMO_CONFIG) --day $(DEMO_DAY) \
		--parity-dir $(DEMO_PARITY_DIR)

# The drills that exist in executable form: fault injection over synthetic days
# and the replay-parity comparison. There is no soak driver in this repository
# and this target does not invent one -- a long unattended run against a live
# recorder is S4's, and the operator drills (kill switch, flatten, resume,
# dispute resolution) are performed by hand against a running deployment, which
# is what sections 6 and 7 of docs/demo_runbook.md are for.
demo-soak-drill:  ## Run the fault-injection and replay-parity drills over synthetic days
	$(PYTHON) -m pytest tests/test_demo_fault_injection.py tests/test_demo_replay_parity.py

recorder-run:  ## Record public Binance market data until interrupted (engineering data)
	$(PYTHON) -m tools.recorder --base-dir $(RECORDER_BASE_DIR) run

recorder-status:  ## What the recorder has on disk. Reads only; writes nothing
	$(PYTHON) -m tools.recorder --base-dir $(RECORDER_BASE_DIR) status

recorder-acceptance:  ## PR-05 acceptance: a bounded live run. Args: RECORDER_SECONDS=3600
	$(PYTHON) -m tools.recorder --base-dir $(RECORDER_BASE_DIR) run \
		--seconds $(RECORDER_SECONDS) --json

multiclock-acquire:  ## Download and verify the Binance 1m source every clock is cut from
	$(PYTHON) -m tools.acquire_multiclock_source --archive-dir $(MULTICLOCK_ARCHIVE_DIR)

verify-multiclock-snapshot:  ## Re-cut all seven clocks from the committed 1m source and check them
	$(PYTHON) -m tools.verify_multiclock_snapshot

train:  ## Train a model. Args: DATASET EPOCHS SEQ_LEN CONTRACT
	$(PYTHON) -m nn.train --dataset $(DATASET) --models-dir $(MODELS) \
		--research-contract $(CONTRACT) --epochs $(EPOCHS) --seq-len $(SEQ_LEN)

research:  ## Train on validation only, leaving the test split sealed
	$(PYTHON) -m nn.train --dataset $(DATASET) --models-dir $(MODELS) \
		--research-contract $(CONTRACT) --epochs $(EPOCHS) --seq-len $(SEQ_LEN) \
		--validation-only

experiment:  ## Grid search scored on validation only. Args: DATASET EPOCHS SEQ_LEN
	$(PYTHON) -m nn.experiment --dataset $(DATASET) --epochs $(EPOCHS) \
		--research-contract $(CONTRACT) \
		--seq-len $(SEQ_LEN) --seed 1 2 3 --lr 1e-4 3e-4 1e-3 \
		--out artifacts/experiments

walkforward:  ## Nested walk-forward validation (train -> inner val -> outer val)
	$(PYTHON) -m nn.walkforward --dataset $(DATASET) --folds 4 --epochs $(EPOCHS) \
		--research-contract $(CONTRACT) \
		--seq-len $(SEQ_LEN) --out artifacts/walkforward

wf-diagnostics:  ## Audit and compare walk-forward runs. Args: RUNS="dir1 dir2 ..."
	$(PYTHON) -m nn.wf_diagnostics $(RUNS)

benchmark:  ## P2a: untuned simple models on MTST's own samples. Args: DATASET SEED
	$(PYTHON) -m nn.benchmark --dataset $(DATASET) --folds 4 \
		--research-contract $(CONTRACT) --seq-len $(SEQ_LEN) --seed $(SEED) \
		--out artifacts/benchmark/btc_p2a_seed_$(SEED)

benchmark-compare:  ## P2a vs the frozen MTST evidence. Args: BENCH="..." MTST="..."
	$(PYTHON) -m nn.benchmark_compare --benchmark $(BENCH) --mtst $(MTST) \
		--dataset $(DATASET) --out artifacts/benchmark/btc_p2a_comparison

# --- Information-set checkpoints: P2b (market structure), P2c (chart structure)
# These run from the committed research snapshot under data/research/, not from
# a locally built dataset, so a fresh clone reproduces them with no VPS, no
# private data and no access to the sealed block.
#
# `nn.p2b` verifies that snapshot itself — all 23 checks of
# `tools.verify_research_snapshot` — before it fits anything, so the
# `verify-research-snapshot` target below is a way to *see* the result, not the
# thing that makes these targets safe. Running the module directly is equally
# safe, which is the point: an integrity guarantee that depends on the operator
# choosing the right make target is a convention, not a guarantee.
#
# `--checkpoint` is required. `ohlcv14` is the control of both checkpoints, so
# the arms cannot say which research question a cell is answering and the cell
# has to be told.
P2B_SETS   ?= ohlcv14 smc_v1 ohlcv14_plus_smc_v1
P2C_SETS   ?= ohlcv14 chart_structure_v1 ohlcv14_plus_chart_structure_v1
P3_SETS    ?= ohlcv14 microstructure_v1 ohlcv14_plus_microstructure_v1
P2B_MODELS ?= logistic_regression lightgbm xgboost
P2B_DIR    ?= artifacts/benchmark
# The nine cells are independent and each estimator is pinned to one thread
# inside the runner, so running several cells at once is both reproducible and
# roughly four times faster on a four-core machine. `p2b-btc` runs them in
# sequence; see docs/research_reproduction.md for the parallel invocation.
P2B_RUNS   = $(foreach s,$(P2B_SETS),$(foreach m,$(P2B_MODELS),$(P2B_DIR)/btc_p2b_$(s)_$(m)))
P2C_RUNS   = $(foreach s,$(P2C_SETS),$(foreach m,$(P2B_MODELS),$(P2B_DIR)/btc_p2c_$(s)_$(m)))
P3_RUNS    = $(foreach s,$(P3_SETS),$(foreach m,$(P2B_MODELS),$(P2B_DIR)/btc_p3_$(s)_$(m)))
# P4's three arms, in the order docs/p4_preregistration.md §2 reports them.
P4_SETS    = ohlcv14 derivatives_v1 ohlcv14_plus_derivatives_v1
P4_RUNS    = $(foreach s,$(P4_SETS),$(foreach m,$(P2B_MODELS),$(P2B_DIR)/btc_p4_$(s)_$(m)))

# P5's three arms, in the order docs/p5_preregistration.md §5 reports them.
P5_SETS    = ohlcv14 mtf_v1 ohlcv14_plus_mtf_v1
P5_RUNS    = $(foreach s,$(P5_SETS),$(foreach m,$(P2B_MODELS),$(P2B_DIR)/btc_p5_$(s)_$(m)))

FUTURES_DRY_RUN_DIR ?= artifacts/futures_dry_run_v1
# Where `trade-snapshot` stages one archive at a time. Point it at a large disk:
# the archives are deleted as they are folded, but one of them has to fit.
TRADE_WORKDIR ?= /tmp/chimera-trades
# Where `derivatives-snapshot` stages one archive at a time. Smaller than the
# trade archives by three orders of magnitude, but the same discipline applies.
DERIVATIVES_WORKDIR ?= /tmp/chimera-derivatives
PROBE_MONTHS  ?= 2

p2b-btc: verify-research-snapshot  ## P2b: all nine cells (3 information sets x 3 models x 4 folds)
	@for s in $(P2B_SETS); do for m in $(P2B_MODELS); do \
		echo "--- $$s x $$m ---"; \
		$(PYTHON) -m nn.p2b --checkpoint P2b --information-set $$s --model $$m \
			--out $(P2B_DIR)/btc_p2b_$${s}_$${m} || exit 1; \
	done; done

p2b-cell:  ## One P2b cell. Args: SET=ohlcv14 MODEL=xgboost
	$(PYTHON) -m nn.p2b --checkpoint P2b --information-set $(SET) --model $(MODEL) \
		--out $(P2B_DIR)/btc_p2b_$(SET)_$(MODEL)

p2b-compare:  ## Join the P2b cells: parity proof, recomputation, deltas
	$(PYTHON) -m nn.p2b_compare --runs $(P2B_RUNS) \
		--out $(P2B_DIR)/btc_p2b_comparison

p2c-btc: verify-research-snapshot  ## P2c: all nine cells (chart structure vs OHLCV14)
	@for s in $(P2C_SETS); do for m in $(P2B_MODELS); do \
		echo "--- $$s x $$m ---"; \
		$(PYTHON) -m nn.p2b --checkpoint P2c --information-set $$s --model $$m \
			--out $(P2B_DIR)/btc_p2c_$${s}_$${m} || exit 1; \
	done; done

p2c-cell:  ## One P2c cell. Args: SET=chart_structure_v1 MODEL=xgboost
	$(PYTHON) -m nn.p2b --checkpoint P2c --information-set $(SET) --model $(MODEL) \
		--out $(P2B_DIR)/btc_p2c_$(SET)_$(MODEL)

p2c-compare:  ## Join the P2c cells: parity proof, recomputation, deltas
	$(PYTHON) -m nn.p2b_compare --runs $(P2C_RUNS) \
		--out $(P2B_DIR)/btc_p2c_comparison

p2b-ablation:  ## Post-hoc: leave-one-family-out. Args: MODEL=xgboost
	$(PYTHON) -m nn.p2b_ablation --full $(P2B_DIR)/btc_p2b_ohlcv14_plus_smc_v1_$(MODEL) \
		--ablations $(P2B_DIR)/btc_p2b_ohlcv14_plus_smc_v1_minus_*_$(MODEL) \
		--control $(P2B_DIR)/btc_p2b_ohlcv14_$(MODEL) \
		--out $(P2B_DIR)/btc_p2b_ablation_$(MODEL)

p2b-regimes:  ## Descriptive: what the four outer periods were
	$(PYTHON) -m nn.p2b_regimes --runs $(P2B_RUNS) --out $(P2B_DIR)/btc_p2b_regimes

# --- P3: trade-level microstructure ----------------------------------------
# P3's source is not the hourly candle. `trade-snapshot` streams Binance's
# public spot aggTrades archive month by month, folds each one into hourly
# sufficient statistics and deletes it before requesting the next, so a five-year
# acquisition needs one archive of disk rather than a billion rows of it.
#
# Run `trade-plan` (no network) and then `trade-probe` (two real archives) before
# committing to the bulk download: the probe reports compressed bytes, extracted
# rows and the epoch unit actually in use, and projects the whole acquisition
# from measurements rather than from an estimate.
#
# The acquisition window is derived from the committed OHLCV snapshot and closes
# at the last hour the research spine reaches — over three months before Styx —
# so no archive that could contain a sealed trade is ever requested.
trade-plan:  ## List the aggTrades archives the acquisition would fetch. No network.
	$(PYTHON) -m tools.export_trade_snapshot --plan

trade-probe:  ## Measure real archives and project the full acquisition. Args: PROBE_MONTHS=2
	$(PYTHON) -m tools.export_trade_snapshot --probe --months $(PROBE_MONTHS)

trade-snapshot:  ## Acquire the P3 trade source and export the hourly snapshot
	$(PYTHON) -m tools.export_trade_snapshot --workdir $(TRADE_WORKDIR)

verify-trade-snapshot:  ## Check the committed trade snapshot: hashes, seal, coverage
	$(PYTHON) -m tools.verify_trade_snapshot

# As with P2b and P2c, `nn.p2b` verifies both snapshots itself before it fits
# anything. These targets are a way to see the result, not the thing that makes
# them safe.
p3-btc: verify-research-snapshot verify-trade-snapshot  ## P3: all nine cells (microstructure vs OHLCV14)
	@for s in $(P3_SETS); do for m in $(P2B_MODELS); do \
		echo "--- $$s x $$m ---"; \
		$(PYTHON) -m nn.p2b --checkpoint P3 --information-set $$s --model $$m \
			--out $(P2B_DIR)/btc_p3_$${s}_$${m} || exit 1; \
	done; done

p3-cell:  ## One P3 cell. Args: SET=microstructure_v1 MODEL=xgboost
	$(PYTHON) -m nn.p2b --checkpoint P3 --information-set $(SET) --model $(MODEL) \
		--out $(P2B_DIR)/btc_p3_$(SET)_$(MODEL)

p3-compare:  ## Join the P3 cells: parity proof, recomputation, deltas
	$(PYTHON) -m nn.p2b_compare --runs $(P3_RUNS) \
		--out $(P2B_DIR)/btc_p3_comparison

# --- P4: derivatives positioning and carry ----------------------------------
# P4's source is not the spot tape at all. `derivatives-snapshot` streams three
# Binance USD-M archives — monthly funding, DAILY open-interest metrics, monthly
# 1h perpetual klines — reduces each to the hourly point-in-time observation the
# features are defined over, and deletes it before requesting the next.
#
# Run `derivatives-plan` (no network) and then `derivatives-probe` before
# committing to the bulk download. The probe is where the open-interest
# availability window stops being an unknown: it binary-searches the archive's
# first published day from HEAD requests alone, and matches each field's schema
# against the preregistered allow-list. It is also where P4-HOLD's own coverage
# is established — one HEAD per day of the region, no archive body — and written
# to `data/research/p4_holdout_coverage.json`, which is the only file the probe
# writes and the one §8.0's availability gate reads for the region.
#
# The window is derived from the committed OHLCV snapshot and closes at the last
# hour the research spine reaches — which is also the hour before P4-HOLD begins,
# so stage 1's own source file structurally cannot contain the region stage 1
# decides whether to open.
#
# **No P4 model runs from these targets.** `p4-cell` and `p4-btc` go through
# `nn.p4_stage1`'s interlock: `data/research/p4_stage1_authorisation.json` must
# say `authorised` *and* `--authorise-fit` must be passed. `p4-status` reports
# what would run and what is currently stopping it, and fits nothing.
derivatives-plan:  ## List the derivatives archives the acquisition would fetch. No network.
	$(PYTHON) -m tools.export_derivatives_snapshot --plan

derivatives-probe:  ## Establish the OI window, each schema and P4-HOLD's coverage. Bounded.
	$(PYTHON) -m tools.export_derivatives_snapshot --probe

derivatives-snapshot:  ## Acquire the P4 derivatives source and export the hourly snapshot
	$(PYTHON) -m tools.export_derivatives_snapshot --workdir $(DERIVATIVES_WORKDIR)

verify-derivatives-snapshot:  ## Check the committed derivatives snapshot: hashes, bounds, coverage
	$(PYTHON) -m tools.verify_derivatives_snapshot

p4-status:  ## What P4 stage 1 would run, and what is stopping it. Fits nothing.
	$(PYTHON) -c "import json, nn.p4_stage1 as s; print(json.dumps(s.describe(), indent=2))"

p4-btc: verify-research-snapshot verify-derivatives-snapshot  ## P4: all nine cells. Needs an authorised interlock.
	@for s in $(P4_SETS); do for m in $(P2B_MODELS); do \
		echo "--- $$s x $$m ---"; \
		$(PYTHON) -m nn.p2b --checkpoint P4 --information-set $$s --model $$m \
			--authorise-fit --out $(P2B_DIR)/btc_p4_$${s}_$${m} || exit 1; \
	done; done

p4-cell:  ## One P4 cell. Args: SET=derivatives_v1 MODEL=xgboost
	$(PYTHON) -m nn.p2b --checkpoint P4 --information-set $(SET) --model $(MODEL) \
		--authorise-fit --out $(P2B_DIR)/btc_p4_$(SET)_$(MODEL)

p4-compare:  ## Join the P4 cells: parity proof, recomputation, deltas
	$(PYTHON) -m nn.p2b_compare --runs $(P4_RUNS) \
		--out $(P2B_DIR)/btc_p4_comparison

# --- P5: higher-timeframe context -------------------------------------------
# P5's family is a function of the same candles the control reads, so there is no
# acquisition step and no second snapshot: `nn.mtf` cuts fully closed 4h and 1d
# bars from the committed OHLCV history and runs the unchanged OHLCV14 engine
# over them. What P5 *does* have is a restricted sample universe — neither higher
# clock has a usable context until it has warmed up — computed once and applied to
# every arm from the same array object.
#
# `p5-decide` is the deciding artifact and it is not optional prose: it recomputes
# the sample universe, checks its digest against the one every cell recorded,
# evaluates the availability gate, and applies the preregistered fold-count rule
# to exactly one cell pair. P2b, P2c and P3 left their bar in a dictionary of
# verdict strings that nothing enforced; this writes down what the checkpoint
# answered.
p5-btc: verify-research-snapshot  ## P5: all nine cells (higher-timeframe context vs OHLCV14)
	@for s in $(P5_SETS); do for m in $(P2B_MODELS); do \
		echo "--- $$s x $$m ---"; \
		$(PYTHON) -m nn.p2b --checkpoint P5 --information-set $$s --model $$m \
			--out $(P2B_DIR)/btc_p5_$${s}_$${m} || exit 1; \
	done; done

p5-cell:  ## One P5 cell. Args: SET=mtf_v1 MODEL=xgboost
	$(PYTHON) -m nn.p2b --checkpoint P5 --information-set $(SET) --model $(MODEL) \
		--out $(P2B_DIR)/btc_p5_$(SET)_$(MODEL)

p5-compare:  ## Join the P5 cells: parity proof, recomputation, deltas
	$(PYTHON) -m nn.p2b_compare --runs $(P5_RUNS) \
		--out $(P2B_DIR)/btc_p5_comparison

p5-decide:  ## Apply P5's preregistered rule to the frozen cells. Decides nothing new.
	$(PYTHON) -m nn.p5_decision --runs $(P5_RUNS) \
		--out $(P2B_DIR)/btc_p5_decision

# --- Futures Execution v1 (engineering, not a research checkpoint) ----------
# Dry-run only: no credential, no network, no live order. `futures-dry-run` runs
# the frozen operational protocol in `tools/futures_dry_run.py` and writes the
# evidence; `futures-dry-run-verify` rechecks a committed report against the
# protocol hash in this build, which is what stops an invariant being weakened
# after it failed. Neither target selects a model, a feature or a threshold, and
# the simulated PnL in the report describes the fill model, not a market.
futures-dry-run:  ## Run the frozen futures dry-run validation protocol
	$(PYTHON) -m tools.futures_dry_run --out $(FUTURES_DRY_RUN_DIR)

futures-dry-run-verify:  ## Recheck the committed futures dry-run report
	$(PYTHON) -m tools.futures_dry_run --verify $(FUTURES_DRY_RUN_DIR)

# Covers primary evidence only — cells and their per-sample predictions.
# Comparisons and ablation tables are derived: `tools.freeze_evidence` refuses
# to hash them, and the test suite regenerates them and checks what they say.
freeze-evidence:  ## Verify a frozen checksum manifest. Args: MANIFEST=artifacts/....txt
	$(PYTHON) -m tools.freeze_evidence --verify $(MANIFEST)

infer:  ## Serve the promoted model on port 3000
	CHIMERA_MODELS_DIR=$(MODELS) uvicorn nn.infer_service:app --host 127.0.0.1 --port 3000

dry-run:  ## Start Freqtrade in dry-run. Args: EXCHANGE STRATEGY
	$(PYTHON) -m tools.run_bot --exchange $(EXCHANGE) --mode $(MODE) --strategy $(STRATEGY)

docker-build:  ## Build all images
	docker compose build

docker-up:  ## Start the whole stack in the background
	docker compose up -d

docker-down:  ## Stop the stack
	docker compose down

docker-logs:  ## Follow logs from all services
	docker compose logs -f

clean:  ## Remove caches and build artifacts (keeps data/ and artifacts/)
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name '*.py[co]' -delete
	rm -rf .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage build dist *.egg-info ray_results
	@echo "Cleaned. data/ and artifacts/ were left alone."
