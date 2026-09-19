"""Re-evaluate ONLY the paired parametric regression models
(svr_paired_6feat, mlp_paired_6feat, VQR) without re-running the full
idle pipeline. Reuses the frozen QML subsample (idle_qml_subsample) from
the existing idle_duration.sqlite and replaces only those rows in
idle_metrics, idle_predictions and idle_decision_metrics."""
from pathlib import Path
import sys
import sqlite3

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qml_thesis.idle_duration import paired_parametric_regression, decision_metrics

CONFIG = ROOT / "configs" / "idle_duration.yaml"
SQLITE = ROOT / "data" / "processed" / "idle_duration.sqlite"
PAIRED_MODELS = ["svr_paired_6feat", "mlp_paired_6feat", "VQR"]


def main():
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    seed = config["seed"]

    with sqlite3.connect(SQLITE) as connection:
        subsample = pd.read_sql_query("SELECT * FROM idle_qml_subsample", connection)
        predictions = pd.read_sql_query("SELECT * FROM idle_predictions", connection)

    arrays = {split: subsample[subsample["split"] == split].reset_index(drop=True)
              for split in ["train", "validation", "test"]}

    new_predictions: list[dict] = []

    def record(model, condition, split, frame, prediction):
        values = np.atleast_1d(np.asarray(prediction, dtype=float))
        for row, value in zip(frame.itertuples(index=False), values):
            new_predictions.append({
                "model": model, "condition": condition, "split": split,
                "station_id": int(row.station_id), "start_ms": int(row.start_ms),
                "duration_seconds": float(row.duration_seconds),
                "prediction": float(np.expm1(value)),
            })

    rows = paired_parametric_regression(config, seed, arrays, record)
    print(f"recomputed {len(rows)} metric rows, {len(new_predictions)} predictions")

    metrics = pd.read_sql_query("SELECT * FROM idle_metrics", sqlite3.connect(SQLITE))
    metrics = metrics[~metrics["model"].isin(PAIRED_MODELS)]
    metrics = pd.concat([metrics, pd.DataFrame(rows)], ignore_index=True)

    predictions = predictions[~predictions["model"].isin(PAIRED_MODELS)]
    predictions = pd.concat([predictions, pd.DataFrame(new_predictions)],
                            ignore_index=True)

    decision = decision_metrics(predictions, config["decision"]["thresholds_seconds"])

    with sqlite3.connect(SQLITE) as connection:
        metrics.to_sql("idle_metrics", connection, index=False, if_exists="replace")
        predictions.to_sql("idle_predictions", connection, index=False, if_exists="replace")
        decision.to_sql("idle_decision_metrics", connection, index=False, if_exists="replace")
    print("tables updated: idle_metrics, idle_predictions, idle_decision_metrics")


if __name__ == "__main__":
    main()
