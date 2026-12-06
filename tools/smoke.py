"""Offline end-to-end smoke test with synthetic data.

    python -m tools.smoke

Walks the whole chain in one process::

    synthetic candles -> validation -> features + labels -> tiny training
    -> model artifact -> reload from disk -> local prediction -> risk decision

Everything is written to a temporary directory and removed afterwards. It runs
on CPU in well under a minute, which is what makes it usable both as a
developer sanity check and as the CI substitute for real training.

Exit code 0 means the engineering checks passed on synthetic inputs.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import tempfile
from pathlib import Path

logger = logging.getLogger("smoke")


def _step(number: int, description: str) -> None:
    logger.info("[%d/8] %s", number, description)


def run_smoke(workdir: Path, rows: int = 1200, epochs: int = 1, seq_len: int = 24) -> dict:
    import numpy as np
    import torch

    from chimera.contracts import CLASS_ORDER, TargetSpec, decide
    from chimera.features import FeatureSpec, compute_features, feature_columns
    from chimera.risk import RiskEngine, RiskLimits
    from nn.data_pipeline import build_dataset, save_dataset, validate_ohlcv
    from nn.dataset import StandardScaler
    from nn.registry import load_model
    from nn.research_contract import SYNTHETIC_CONTRACT_ID
    from nn.train import main as train_main
    from nn.train import predict_proba
    from tools.make_sample_data import SEALED_TEST_START_UTC, generate_candles

    results: dict = {}

    _step(1, "generate synthetic candles")
    candles = generate_candles(rows, seed=11)
    candles, report = validate_ohlcv(candles, "1h")
    results["candles"] = {"rows": len(candles), "validation": report.to_dict()}

    _step(2, "build features and cost-aware labels")
    target_spec = TargetSpec(horizon=4)
    frame, metadata = build_dataset(
        candles,
        FeatureSpec(),
        target_spec,
        exchange="synthetic",
        pair="SYNTH/USDT",
        timeframe="1h",
        validation=report.to_dict(),
    )
    dataset_path = workdir / "dataset.parquet"
    save_dataset(dataset_path, frame, metadata)
    results["dataset"] = {
        "rows": len(frame),
        "class_balance": metadata.class_balance,
        "features": len(feature_columns()),
    }

    _step(3, "train a tiny model")
    models_dir = workdir / "models"
    exit_code = train_main(
        [
            "--dataset",
            str(dataset_path),
            "--models-dir",
            str(models_dir),
            # The synthetic series has its own committed research contract. The
            # BTC one would (correctly) refuse this dataset: a sealed instant is
            # only meaningful for the market it was declared for.
            "--research-contract",
            SYNTHETIC_CONTRACT_ID,
            "--validation-only",
            "--epochs",
            str(epochs),
            "--seq-len",
            str(seq_len),
            "--batch-size",
            "64",
            "--d-model",
            "32",
            "--n-heads",
            "2",
            "--num-layers",
            "1",
            "--device",
            "cpu",
        ]
    )
    if exit_code != 0:
        raise RuntimeError(f"training exited with {exit_code}")

    versions = sorted(p for p in models_dir.iterdir() if p.is_dir())
    if not versions:
        raise RuntimeError("training produced no model artifact")
    model_dir = versions[-1]
    results["training"] = {"version": model_dir.name}

    _step(4, "reload the artifact from disk")
    model, model_metadata = load_model(model_dir)
    results["reload"] = {
        "version": model_metadata.model_version,
        "sequence_length": model_metadata.sequence_length,
        "n_features": model_metadata.n_features,
        "threshold": model_metadata.decision_threshold,
    }
    class_names = [cls.value for cls in CLASS_ORDER]
    if model_metadata.class_order != class_names:
        raise RuntimeError("reloaded metadata disagrees with the class order")

    _step(5, "compute and scale a feature window")
    inference_candles = candles.loc[candles["date"] < SEALED_TEST_START_UTC]
    features = compute_features(inference_candles, model_metadata.feature_spec)
    if list(features.columns) != model_metadata.feature_names:
        raise RuntimeError("reloaded metadata disagrees with the feature contract")

    mean = np.asarray(model_metadata.scaler_mean, dtype=np.float64)
    std = np.asarray(model_metadata.scaler_std, dtype=np.float64)
    expected_scaler_shape = (model_metadata.n_features,)
    if mean.shape != expected_scaler_shape or std.shape != expected_scaler_shape:
        raise RuntimeError("scaler parameters do not match the feature count")
    if not (np.isfinite(mean).all() and np.isfinite(std).all() and (std > 0).all()):
        raise RuntimeError("scaler parameters must be finite with positive deviations")

    window = features.iloc[-model_metadata.sequence_length :].to_numpy()
    expected_window_shape = (model_metadata.sequence_length, model_metadata.n_features)
    if window.shape != expected_window_shape or not np.isfinite(window).all():
        raise RuntimeError(
            f"expected a finite feature window of shape {expected_window_shape}, "
            f"got shape {window.shape}"
        )
    scaled = StandardScaler(mean, std).transform(window)

    _step(6, "predict locally from the reloaded artifact")
    device = torch.device("cpu")
    proba = predict_proba(model, scaled[None, ...], device)
    if (
        proba.shape != (1, len(class_names))
        or not np.isfinite(proba).all()
        or not ((0.0 <= proba) & (proba <= 1.0)).all()
        or not np.isclose(proba.sum(), 1.0)
    ):
        raise RuntimeError(f"model returned invalid probabilities: {proba!r}")
    probabilities = dict(zip(class_names, proba[0].tolist()))
    threshold = model_metadata.decision_threshold
    signal = decide(probabilities, threshold)
    results["prediction"] = {
        "model_version": model_metadata.model_version,
        "probabilities": probabilities,
        "confidence": max(probabilities.values()),
        "decision_threshold": threshold,
        "signal": signal.value,
    }

    _step(7, "confirm a short window is rejected")
    try:
        predict_proba(model, scaled[None, :-1], device)
    except ValueError:
        results["shape_rejection"] = True
    else:
        raise RuntimeError("model accepted a short feature window")

    _step(8, "check sizing and the kill switch")
    engine = RiskEngine(RiskLimits(), state_path=workdir / "risk_state.json")
    engine.update_equity(10_000.0)
    entry_price = float(inference_candles["close"].iloc[-1])
    decision = engine.evaluate_entry(
        pair="SYNTH/USDT",
        equity=10_000.0,
        entry_price=entry_price,
        stop_price=entry_price * 0.95,
        data_delay_s=0.0,
        inference_age_s=0.0,
    )
    results["risk"] = {
        "signal": signal.value,
        "allowed": decision.allowed,
        "reason": decision.reason,
        "stake": round(decision.stake, 2),
    }

    # 1% of 10k risked over a 5% stop is 2000 notional, within the 25% equity
    # cap. The sizing check applies regardless of the model's signal.
    if not decision.allowed:
        raise RuntimeError(f"healthy risk engine refused an entry: {decision.reason}")
    expected = min(10_000.0 * 0.01 / 0.05, 10_000.0 * 0.25)
    if abs(decision.stake - expected) > 1e-6:
        raise RuntimeError(f"sizing wrong: expected {expected}, got {decision.stake}")

    # A halted engine must refuse regardless of the signal.
    engine.halt("smoke test")
    halted = engine.evaluate_entry(
        pair="SYNTH/USDT",
        equity=10_000.0,
        entry_price=entry_price,
        stop_price=entry_price * 0.95,
    )
    if halted.allowed:
        raise RuntimeError("halted risk engine approved an entry")
    results["kill_switch"] = {"allowed": halted.allowed, "reason": halted.reason}

    return results


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    parser = argparse.ArgumentParser(description="End-to-end smoke test.")
    parser.add_argument("--rows", type=int, default=1200)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=24)
    parser.add_argument("--keep", action="store_true", help="Keep the temp directory.")
    args = parser.parse_args(argv)

    workdir = Path(tempfile.mkdtemp(prefix="chimera-smoke-"))
    try:
        results = run_smoke(workdir, rows=args.rows, epochs=args.epochs, seq_len=args.seq_len)
    except Exception as exc:  # noqa: BLE001 - the point is to report the failure
        logger.error("SMOKE FAILED: %s", exc, exc_info=True)
        return 1
    finally:
        if args.keep:
            logger.info("Kept %s", workdir)
        else:
            shutil.rmtree(workdir, ignore_errors=True)

    print("\n" + json.dumps(results, indent=2, default=str))
    print("\nSMOKE OK: offline research and risk checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
