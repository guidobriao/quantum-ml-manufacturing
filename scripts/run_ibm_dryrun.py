"""IBM Quantum Open plan: QSVC pilot on a real QPU (phase-2 hardware condition).

Builds the ComputeUncompute fidelity kernel (ZZFeatureMap 6 qubits, reps=2,
linear entanglement) for the parallel-experiment supervised subset, on the
least-busy available Open-plan backend, at 256 shots. Trains QSVC on the
hardware train kernel and evaluates on the hardware test kernel. Appends the
hardware condition to parallel_experiment.sqlite alongside the local
ideal/shots/noise conditions.

Budget: ~5.2k circuits x 256 shots ≈ 1.7 min QPU time (verify plan limits).
"""
from pathlib import Path
import sqlite3
import sys

import numpy as np
import pandas as pd
import yaml
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import zz_feature_map
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qml_thesis.parallel_experiment import load_windows
from qml_thesis.common_io import assign_temporal_split
from qml_thesis.qml_common import supervised_qml_sample, LABEL_MAP

SHOTS = 256
BATCH = 300          # circuits per job (keep jobs few: queue is per-job)
JOB_LOG = ROOT / "results/hardware/job_log.txt"


def fidelity_circuits(feature_map, x_a: np.ndarray, x_b: np.ndarray) -> QuantumCircuit:
    """One ComputeUncompute circuit per kernel entry, measured on all qubits."""
    circuit = QuantumCircuit(feature_map.num_qubits, feature_map.num_qubits)
    circuit.compose(feature_map.assign_parameters(x_a), inplace=True)
    circuit.compose(feature_map.assign_parameters(x_b).inverse(), inplace=True)
    circuit.measure_all(add_bits=False)
    return circuit


def best_linear_chain(backend) -> list[int]:
    """Pick the connected 6-qubit path with the best 2-qubit error rates."""
    properties = backend.target
    candidates = []
    coupling = {pair[0] for pair in properties.operation_names if "cx" in pair} # fallback
    # simpler and robust: iterate over coupling map edges, build 6-paths greedily
    graph = {}
    for (a, b) in backend.coupling_map:
        graph.setdefault(a, set()).add(b)
        graph.setdefault(b, set()).add(a)
    def path_error(path):
        err = 0.0
        for i in range(len(path) - 1):
            try:
                err += properties["cx"][(path[i], path[i + 1])].error or 0.5
            except KeyError:
                try:
                    err += properties["cx"][(path[i + 1], path[i])].error or 0.5
                except KeyError:
                    return 1e9
        return err
    for start in graph:
        stack = [[start]]
        while stack:
            path = stack.pop()
            if len(path) == 6:
                candidates.append((path_error(path), path))
                continue
            for nxt in graph[path[-1]] - set(path):
                stack.append(path + [nxt])
    return min(candidates)[1] if candidates else list(range(6))


def run() -> dict:
    config = yaml.safe_load((ROOT / "configs/parallel_experiment.yaml").read_text())
    seed = config["seed"]
    features = config["features"]["energy"]

    # dataset: same supervised subset as the local pilot
    frame = load_windows(Path(config["source"]["ground_truth_sqlite"]), features)
    frame = assign_temporal_split(frame, config["split"])
    sample = supervised_qml_sample(frame, config["sampling"]["supervised_per_class"])
    train = sample[sample["split"] == "train"]
    test = sample[sample["split"] == "test"]
    from sklearn.preprocessing import MinMaxScaler
    scaler = MinMaxScaler(feature_range=(0.0, np.pi)).fit(train[features].to_numpy())
    x_train = scaler.transform(train[features].to_numpy())
    x_test = scaler.transform(test[features].to_numpy())
    y_train = train["state_4"].map(LABEL_MAP).astype(int).to_numpy()
    y_test = test["state_4"].map(LABEL_MAP).astype(int).to_numpy()

    # backend: least busy among available Open-plan devices
    from qiskit_aer import AerSimulator
    backend = AerSimulator()
    try:
        print(f"backend: {backend.name} (pending jobs: {backend.status().pending_jobs})")
    except AttributeError:
        print(f"backend: local {type(backend).__name__} (dry-run)")
    try:
        chain = best_linear_chain(backend)
        print(f"qubit chain: {chain}")
    except Exception:
        chain = None
        print("qubit chain: n/a (backend locale senza coupling map, dry-run)")
    print(f"qubit chain: {chain}")

    feature_map = zz_feature_map(len(features), reps=2, entanglement="linear")

    # kernel entries: full train + test-vs-train, on hardware
    def hardware_kernel(x_rows, x_cols):
        circuits = [fidelity_circuits(feature_map, a, b)
                    for a in x_rows for b in x_cols]
        circuits = transpile(circuits, backend=backend, optimization_level=1)
        fidelities = []
        with JOB_LOG.open("a") as log:
            for i in range(0, len(circuits), BATCH):
                job = SamplerV2(mode=backend).run(
                    circuits[i:i + BATCH], shots=SHOTS)
                log.write(f"{backend.name}\t{job.job_id()}\n"); log.flush()
                print(f"batch {i // BATCH + 1}/"
                      f"{(len(circuits) + BATCH - 1) // BATCH} job={job.job_id()}")
                result = job.result()
                for pub in result:
                    counts = pub.join_data().get_counts()
                    fidelities.append(counts.get("0" * feature_map.num_qubits, 0) / SHOTS)
        return np.array(fidelities).reshape(len(x_rows), len(x_cols))

    k_train = hardware_kernel(x_train, x_train)
    k_test = hardware_kernel(x_test, x_train)
    print("kernel train shape:", k_train.shape)
    print("kernel test shape:", k_test.shape)
    print("diagonale train (deve essere ~1):", float(np.diag(k_train).mean()))
    print("off-diagonale train:",
          float((k_train.sum() - np.trace(k_train)) / (k_train.size - len(k_train))))

    # QSVC on precomputed hardware kernels (same estimator as the local pilot)
    from sklearn.svm import SVC
    model = SVC(kernel="precomputed", class_weight="balanced")
    model.fit(k_train, y_train)
    prediction = model.predict(k_test)
    from sklearn.metrics import accuracy_score, f1_score
    rows = [{"row": "supervised", "model": "QSVC_hardware", "split": "test",
             "n": int(len(y_test)),
             "accuracy": accuracy_score(y_test, prediction),
             "f1_macro": f1_score(y_test, prediction, average="macro")}]

    # persist: metrics + both raw kernels for provenance
    dryrun_dir = ROOT / "results/hardware/dryrun"
    dryrun_dir.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(dryrun_dir / "dryrun.sqlite") as connection:
        pd.DataFrame(rows).to_sql("dryrun_metrics", connection, index=False)
    np.save(dryrun_dir / "k_train_dryrun.npy", k_train)
    np.save(dryrun_dir / "k_test_dryrun.npy", k_test)
    print("dry-run: scritto SOLO in results/hardware/dryrun/ (database canonico intatto)")
    return {"rows": rows}


if __name__ == "__main__":
    print(run())