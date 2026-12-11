from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PAPER_ANALYSIS = RESULTS / "paper_analysis"
FIGURES = PAPER_ANALYSIS / "figures"
TRAIN_CLIENTS = ROOT / "data" / "processed" / "geolife" / "clients" / "train"
POI_PROFILE = ROOT / "data" / "processed" / "geolife" / "poi" / "poi_profile.csv"
EMBEDDING_SEQUENCE_FILE = (
    ROOT
    / "data"
    / "noisy"
    / "geolife"
    / "sequences"
    / "geolife_distance_recovered_sequences_v2.npz"
)


@dataclass(frozen=True)
class Experiment:
    key: str
    label: str
    method: str
    condition: str
    clients_csv: Path


def _experiment(
    key: str,
    label: str,
    method: str,
    condition: str,
    relative_path: str,
) -> Experiment:
    return Experiment(key, label, method, condition, RESULTS / relative_path)


PRIMARY_EXPERIMENTS = [
    _experiment("cpf_clean", "CPF-POI", "CPF-POI", "Clean", "cpf_poi/clean_full_round15_personalized_clients.csv"),
    _experiment("cpf_distance", "CPF-POI", "CPF-POI", "Distance recovered", "cpf_poi/distance_recovered_v2_g1e4_clients.csv"),
    _experiment("cpf_random", "CPF-POI", "CPF-POI", "Random recovered", "cpf_poi/random_recovered_v2_g1e4_clients.csv"),
    _experiment("no_locrec_distance", "CPF-POI w/o LocRec", "CPF-POI w/o LocRec", "Distance noisy", "cpf_poi/wolocrec_distance_v2_gamma1e4_clients.csv"),
    _experiment("no_locrec_random", "CPF-POI w/o LocRec", "CPF-POI w/o LocRec", "Random noisy", "cpf_poi/wolocrec_random_v2_gamma1e4_clients.csv"),
    _experiment("no_cluster_distance", "CPF-POI w/o clustering", "CPF-POI w/o clustering", "Distance recovered", "cpf_poi/distance_recovered_v2_no_clustering_g1e4_controlled_clients.csv"),
    _experiment("fedavg_distance", "CPF model + FedAvg", "CPF model + FedAvg", "Distance recovered", "fedavg/distance_recovered_v2/round_015_clients.csv"),
    _experiment("fedavg_random", "CPF model + FedAvg", "CPF model + FedAvg", "Random recovered", "fedavg/random_recovered_v2/round_015_clients.csv"),
    _experiment("perfedavg_distance", "CPF model + Per-FedAvg", "CPF model + Per-FedAvg", "Distance recovered", "perfedavg/distance_recovered_v2/round_015_clients.csv"),
    _experiment("perfedavg_random", "CPF model + Per-FedAvg", "CPF model + Per-FedAvg", "Random recovered", "perfedavg/random_recovered_v2/round_015_clients.csv"),
]

METRIC_ALIASES = {
    "samples": "test_samples",
    "acc_at_1": "acc1",
    "acc_at_5": "acc5",
}
REQUIRED_METRICS = {"user_id", "test_samples", "loss", "acc1", "acc5", "mrr"}


def load_client_results(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Client results file not found: {path}")

    frame = pd.read_csv(path).rename(columns=METRIC_ALIASES)
    missing = REQUIRED_METRICS - set(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    if frame.empty:
        raise ValueError(f"Client results file is empty: {path}")
    if frame["user_id"].duplicated().any():
        raise ValueError(f"Duplicate user IDs in {path}")

    frame["user_id"] = pd.to_numeric(frame["user_id"], errors="raise").astype(int)
    numeric = ["test_samples", "loss", "acc1", "acc5", "mrr"]
    frame[numeric] = frame[numeric].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(frame[numeric].to_numpy(dtype=np.float64)).all():
        raise ValueError(f"Non-finite result values in {path}")
    if (frame["test_samples"] < 0).any():
        raise ValueError(f"Negative test-sample count in {path}")
    if (frame["test_samples"] == 0).any():
        raise ValueError(f"Zero-test-sample users must be excluded from {path}")
    for metric in ("acc1", "acc5", "mrr"):
        if ((frame[metric] < 0) | (frame[metric] > 1)).any():
            raise ValueError(f"{metric} must be in [0, 1] in {path}")
    return frame.sort_values("user_id").reset_index(drop=True)


def validate_primary_results() -> dict[str, pd.DataFrame]:
    loaded = {
        run.key: load_client_results(run.clients_csv)
        for run in PRIMARY_EXPERIMENTS
    }
    reference = loaded["cpf_distance"][["user_id", "test_samples"]]
    for key, frame in loaded.items():
        actual = frame[["user_id", "test_samples"]]
        if not actual.equals(reference):
            raise ValueError(
                f"{key} does not use the same test clients/samples as "
                "CPF-POI distance. Refusing an unpaired comparison."
            )
    return loaded


def aggregate_metrics(frame: pd.DataFrame) -> dict[str, float | int]:
    samples = frame["test_samples"].to_numpy(dtype=np.float64)
    row: dict[str, float | int] = {
        "clients": int(len(frame)),
        "test_samples": int(samples.sum()),
    }
    for metric in ("loss", "acc1", "acc5", "mrr"):
        values = frame[metric].to_numpy(dtype=np.float64)
        row[f"micro_{metric}"] = float(np.average(values, weights=samples))
        row[f"macro_{metric}"] = float(values.mean())
    return row


def write_main_results(
    loaded: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    records = []
    for experiment in PRIMARY_EXPERIMENTS:
        record = {
            "experiment": experiment.key,
            "method": experiment.method,
            "condition": experiment.condition,
        }
        record.update(aggregate_metrics(loaded[experiment.key]))
        records.append(record)
    frame = pd.DataFrame(records)
    frame.to_csv(PAPER_ANALYSIS / "validated_main_results.csv", index=False)
    return frame


def plot_geolife_cdfs(loaded: dict[str, pd.DataFrame]) -> None:
    conditions = ("Distance recovered", "Random recovered")
    methods = (
        "CPF-POI",
        "CPF-POI w/o LocRec",
        "CPF model + FedAvg",
        "CPF model + Per-FedAvg",
    )
    keys = {
        ("CPF-POI", "Distance recovered"): "cpf_distance",
        ("CPF-POI", "Random recovered"): "cpf_random",
        ("CPF-POI w/o LocRec", "Distance recovered"): "no_locrec_distance",
        ("CPF-POI w/o LocRec", "Random recovered"): "no_locrec_random",
        ("CPF model + FedAvg", "Distance recovered"): "fedavg_distance",
        ("CPF model + FedAvg", "Random recovered"): "fedavg_random",
        ("CPF model + Per-FedAvg", "Distance recovered"): "perfedavg_distance",
        ("CPF model + Per-FedAvg", "Random recovered"): "perfedavg_random",
    }
    metric_labels = {"acc1": "Acc@1", "mrr": "MRR"}

    fig, axes = plt.subplots(2, 2, figsize=(12, 9), sharey=True)
    for row, metric in enumerate(("acc1", "mrr")):
        for column, condition in enumerate(conditions):
            axis = axes[row, column]
            for method in methods:
                values = np.sort(loaded[keys[(method, condition)]][metric].to_numpy())
                axis.step(
                    values,
                    np.arange(1, len(values) + 1) / len(values),
                    where="post",
                    label=method,
                )
            axis.set_title(f"{condition} - {metric_labels[metric]}")
            axis.set_xlabel(f"Per-client {metric_labels[metric]}")
            axis.grid(True, alpha=0.25)
            axis.set_xlim(left=0)
    axes[0, 0].set_ylabel("Fraction of clients")
    axes[1, 0].set_ylabel("Fraction of clients")
    axes[0, 1].legend(loc="lower right", fontsize=8)
    fig.suptitle("GeoLife client-level CDFs (121 test clients; CPF local model variants)")
    fig.tight_layout()
    fig.savefig(FIGURES / "figure5_geolife_client_cdfs.png", dpi=220)
    plt.close(fig)


def plot_main_metrics(loaded: dict[str, pd.DataFrame]) -> None:
    methods = (
        "CPF-POI",
        "CPF-POI w/o LocRec",
        "CPF model + FedAvg",
        "CPF model + Per-FedAvg",
    )
    conditions = ("Distance recovered", "Random recovered")
    keys = {
        ("CPF-POI", "Distance recovered"): "cpf_distance",
        ("CPF-POI", "Random recovered"): "cpf_random",
        ("CPF-POI w/o LocRec", "Distance recovered"): "no_locrec_distance",
        ("CPF-POI w/o LocRec", "Random recovered"): "no_locrec_random",
        ("CPF model + FedAvg", "Distance recovered"): "fedavg_distance",
        ("CPF model + FedAvg", "Random recovered"): "fedavg_random",
        ("CPF model + Per-FedAvg", "Distance recovered"): "perfedavg_distance",
        ("CPF model + Per-FedAvg", "Random recovered"): "perfedavg_random",
    }

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    metric_labels = {"acc1": "Acc@1", "acc5": "Acc@5", "mrr": "MRR"}
    for axis, metric in zip(axes, ("acc1", "acc5", "mrr")):
        positions = np.arange(len(methods))
        width = 0.36
        for offset, condition in zip((-width / 2, width / 2), conditions):
            scores = [
                aggregate_metrics(loaded[keys[(method, condition)]])[f"micro_{metric}"]
                for method in methods
            ]
            axis.bar(positions + offset, scores, width, label=condition)
        axis.set_title(metric_labels[metric])
        axis.set_xticks(positions, methods, rotation=25, ha="right")
        axis.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Micro average")
    axes[-1].legend(fontsize=8)
    fig.suptitle("V2 GeoLife results - same 121 test clients (Per-FedAvg beta=1e-4)")
    fig.tight_layout()
    fig.savefig(FIGURES / "main_results.png", dpi=220)
    plt.close(fig)


def plot_paper_table3_comparison(
    loaded: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    paper_metrics = {
        "Clean": {"acc1": 3.4677, "acc5": 8.7231, "mrr": 5.6555},
        "Distance recovered": {"acc1": 3.2709, "acc5": 8.3013, "mrr": 5.3933},
        "Random recovered": {"acc1": 3.0388, "acc5": 7.9687, "mrr": 5.0778},
    }
    experiment_keys = {
        "Clean": "cpf_clean",
        "Distance recovered": "cpf_distance",
        "Random recovered": "cpf_random",
    }
    metric_labels = {"acc1": "Acc@1", "acc5": "Acc@5", "mrr": "MRR"}
    rows = []
    for condition, experiment_key in experiment_keys.items():
        local = aggregate_metrics(loaded[experiment_key])
        for metric, label in metric_labels.items():
            local_percent = float(local[f"micro_{metric}"]) * 100
            paper_percent = paper_metrics[condition][metric]
            rows.append(
                {
                    "condition": condition,
                    "metric": label,
                    "paper_table_iii_percent": paper_percent,
                    "local_micro_percent": local_percent,
                    "local_minus_paper_percentage_points": local_percent - paper_percent,
                    "local_clients": local["clients"],
                    "paper_cohort": "GeoLife paper cohort (86 selected users)",
                    "local_cohort": "GeoLife reproduction cohort (121 test clients)",
                    "paper_source": "Table III, CPF-POI row",
                    "aggregation_note": "Local values are sample-weighted micro averages; paper aggregation protocol may differ",
                }
            )
    comparison = pd.DataFrame(rows)
    comparison.to_csv(PAPER_ANALYSIS / "table3_cpf_comparison.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    conditions = list(experiment_keys)
    positions = np.arange(len(conditions))
    width = 0.36
    for axis, (metric, label) in zip(axes, metric_labels.items()):
        local = [
            float(aggregate_metrics(loaded[experiment_keys[condition]])[f"micro_{metric}"]) * 100
            for condition in conditions
        ]
        paper = [paper_metrics[condition][metric] for condition in conditions]
        axis.bar(positions - width / 2, paper, width, label="Paper Table III")
        axis.bar(positions + width / 2, local, width, label="This reproduction")
        axis.set_title(label)
        axis.set_xticks(positions, ["Clean", "Distance\nrecovered", "Random\nrecovered"])
        axis.set_ylabel("Percent")
        axis.grid(axis="y", alpha=0.25)
    axes[-1].legend(fontsize=8)
    fig.suptitle(
        "CPF-POI GeoLife results vs. paper (paper: 86 selected users; local: "
        "121 test clients; local values are sample-weighted)"
    )
    fig.tight_layout()
    fig.savefig(FIGURES / "table3_cpf_comparison.png", dpi=220)
    plt.close(fig)
    return comparison


def plot_ablation(loaded: dict[str, pd.DataFrame]) -> None:
    entries = [
        ("Distance", "Full CPF-POI", "cpf_distance"),
        ("Distance", "w/o LocRec", "no_locrec_distance"),
        ("Distance", "w/o clustering", "no_cluster_distance"),
        ("Random", "Full CPF-POI", "cpf_random"),
        ("Random", "w/o LocRec", "no_locrec_random"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    metrics = (("acc1", "Acc@1"), ("acc5", "Acc@5"), ("mrr", "MRR"))
    labels = [f"{condition}\n{method}" for condition, method, _ in entries]
    for axis, (metric, title) in zip(axes, metrics):
        values = [
            aggregate_metrics(loaded[key])[f"micro_{metric}"]
            for _, _, key in entries
        ]
        axis.bar(np.arange(len(entries)), values, color="#4472C4")
        axis.set_title(title)
        axis.set_xticks(np.arange(len(entries)), labels, rotation=30, ha="right")
        axis.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Micro average")
    fig.suptitle("Controlled v2 ablations (gamma=1e-4)")
    fig.tight_layout()
    fig.savefig(FIGURES / "ablation_comparison.png", dpi=220)
    plt.close(fig)


def load_checkpoint_metadata(label: str) -> dict:
    path = ROOT / "checkpoints" / "cpf_poi" / label / "latest.pt"
    if not path.is_file():
        raise FileNotFoundError(f"CPF metadata checkpoint not found: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError(f"Unsupported checkpoint metadata: {path}")
    return payload


def plot_cluster_sizes() -> None:
    labels = {
        "Clean": "clean_full",
        "Distance recovered": "distance_recovered_v2_g1e4",
        "Random recovered": "random_recovered_v2_g1e4",
    }
    fig, axis = plt.subplots(figsize=(8, 5))
    x = np.arange(1, 11)
    width = 0.24
    for index, (condition, label) in enumerate(labels.items()):
        meta = load_checkpoint_metadata(label)
        assignments = torch.as_tensor(meta["assignments"]).long()
        client_ids = list(meta["client_ids"])
        clusters = int(meta["num_clusters"])
        if assignments.numel() != len(client_ids) or clusters != 10:
            raise ValueError(f"Invalid cluster metadata in {label}")
        sizes = torch.bincount(assignments, minlength=clusters).numpy()
        if sizes.tolist() != list(meta["cluster_sizes"]):
            raise ValueError(f"Cluster sizes do not match assignments in {label}")
        axis.bar(x + (index - 1) * width, np.sort(sizes)[::-1], width, label=condition)
    axis.set_xticks(x, [f"{i}" for i in x])
    axis.set_xlabel("Cluster size rank (largest to smallest; labels are permutation-invariant)")
    axis.set_ylabel("Number of clients")
    axis.set_title("Adaptive CPF-POI cluster-size distributions (K=10)")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "figure7_cluster_sizes.png", dpi=220)
    plt.close(fig)


def _read_summary_metadata(summary_path: Path) -> dict[str, str]:
    metadata: dict[str, str] = {}
    for line in summary_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            metadata[key.strip().lower()] = value.strip()
    return metadata


def _checkpoint_for_summary(summary_path: Path) -> tuple[dict, str]:
    metadata = _read_summary_metadata(summary_path)
    checkpoint_root = metadata.get("checkpoint root")
    if not checkpoint_root:
        raise ValueError(f"Missing checkpoint root in {summary_path}")
    latest = Path(checkpoint_root).parent / "latest.pt"
    if not latest.is_file():
        raise FileNotFoundError(f"Run metadata checkpoint not found: {latest}")
    payload = torch.load(latest, map_location="cpu", weights_only=False)
    return payload, metadata.get("sequence file", "")


def _sweep_record(stem: str, expected_k: int, expected_gamma: float) -> tuple[pd.DataFrame, dict]:
    summary = RESULTS / "cpf_poi" / f"{stem}_summary.txt"
    clients = RESULTS / "cpf_poi" / f"{stem}_clients.csv"
    if not summary.is_file():
        raise FileNotFoundError(f"Hyperparameter summary not found: {summary}")
    frame = load_client_results(clients)
    payload, sequence = _checkpoint_for_summary(summary)
    if Path(sequence).name != "geolife_distance_recovered_sequences_v2.npz":
        raise ValueError(f"{stem} does not reference the v2 distance sequence")
    if int(payload.get("num_clusters", -1)) != expected_k:
        raise ValueError(f"{stem} checkpoint K does not match expected K={expected_k}")
    if not np.isclose(float(payload.get("gamma", np.nan)), expected_gamma):
        raise ValueError(f"{stem} checkpoint gamma does not match {expected_gamma}")
    return frame, payload


def plot_hyperparameters() -> None:
    k_runs = [
        (5, "distance_recovered_v2_g1e4_k5", 5, 1e-4),
        (10, "distance_recovered_v2_g1e4", 10, 1e-4),
        (15, "distance_recovered_v2_g1e4_k15", 15, 1e-4),
    ]
    gamma_runs = [
        (1e-2, "distance_recovered_v2_g1e2_k10", 10, 1e-2),
        (1e-3, "distance_recovered_v2_g1e3_k10", 10, 1e-3),
        (1e-4, "distance_recovered_v2_g1e4", 10, 1e-4),
        (1e-5, "distance_recovered_v2_g1e5_k10", 10, 1e-5),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for x, stem, k, gamma in k_runs:
        frame, _ = _sweep_record(stem, k, gamma)
        summary = aggregate_metrics(frame)
        axes[0].scatter(x, summary["micro_acc1"], color="#4472C4")
        axes[0].annotate(f"K={x}", (x, summary["micro_acc1"]), xytext=(3, 5), textcoords="offset points")
    axes[0].axvline(10, color="gray", linestyle="--", linewidth=1)
    axes[0].set_xlabel("Number of clusters K")
    axes[0].set_ylabel("Micro Acc@1")
    axes[0].set_title("K sensitivity (gamma=1e-4)")
    axes[0].grid(alpha=0.25)

    gamma_points = []
    for gamma, stem, k, expected_gamma in gamma_runs:
        frame, _ = _sweep_record(stem, k, expected_gamma)
        gamma_points.append((gamma, aggregate_metrics(frame)["micro_acc1"]))
    gamma_points.sort()
    gamma_x, gamma_y = zip(*gamma_points)
    axes[1].plot(gamma_x, gamma_y, marker="o", color="#C55A11")
    axes[1].axvline(1e-4, color="gray", linestyle="--", linewidth=1, label="GeoLife paper setting")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("Regularization coefficient gamma")
    axes[1].set_ylabel("Micro Acc@1")
    axes[1].set_title("Gamma sensitivity (K=10)")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8)
    fig.suptitle("Hyperparameter analysis on v2 distance-recovered sequences")
    fig.tight_layout()
    fig.savefig(FIGURES / "figure9_hyperparameters.png", dpi=220)
    plt.close(fig)


def plot_noise_conditions(loaded: dict[str, pd.DataFrame]) -> None:
    conditions = [
        ("Clean", "cpf_clean"),
        ("Distance\nrecovered", "cpf_distance"),
        ("Random\nrecovered", "cpf_random"),
        ("Distance\nw/o LocRec", "no_locrec_distance"),
        ("Random\nw/o LocRec", "no_locrec_random"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for axis, metric, title in zip(axes, ("acc1", "mrr"), ("Acc@1", "MRR")):
        values = [aggregate_metrics(loaded[key])[f"micro_{metric}"] for _, key in conditions]
        axis.bar(np.arange(len(values)), values, color=["#70AD47", "#4472C4", "#ED7D31", "#5B9BD5", "#F4B183"])
        axis.set_xticks(np.arange(len(values)), [label for label, _ in conditions])
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Micro average")
    fig.suptitle("Noise-condition comparison (one configured level per noise type)")
    fig.text(0.5, 0.01, "Distance: zeta=1e4; random: 60 m radius. This is not a multi-level severity sweep.", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    fig.savefig(FIGURES / "figure10_noise_conditions.png", dpi=220)
    plt.close(fig)


def plot_recovery_diagnostics() -> None:
    rows = []
    for noise_type in ("distance", "random"):
        path = ROOT / "data" / "noisy" / "geolife" / f"geolife_checkins_{noise_type}_recovered.csv.gz"
        if not path.is_file():
            raise FileNotFoundError(f"Recovery output not found: {path}")
        frame = pd.read_csv(path, usecols=["poi_id", "recovered_poi_id", "noise_distance_m"])
        if frame.empty or not np.isfinite(frame["noise_distance_m"]).all():
            raise ValueError(f"Invalid recovery diagnostics in {path}")
        rows.append((noise_type, frame))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    labels, accuracy = [], []
    for label, frame in rows:
        labels.append(label.title())
        accuracy.append(float((frame["poi_id"] == frame["recovered_poi_id"]).mean()))
        axes[1].hist(frame["noise_distance_m"], bins=35, alpha=0.55, density=True, label=label.title())
    axes[0].bar(labels, accuracy, color=["#4472C4", "#ED7D31"])
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("POI recovery accuracy")
    axes[0].grid(axis="y", alpha=0.25)
    axes[1].set_xlabel("Injected displacement (m)")
    axes[1].set_ylabel("Density")
    axes[1].legend()
    axes[1].grid(alpha=0.25)
    fig.suptitle("Synthetic-noise recovery diagnostics")
    fig.tight_layout()
    fig.savefig(FIGURES / "recovery_diagnostics.png", dpi=220)
    plt.close(fig)


def plot_embedding_distances() -> dict[str, int | float]:
    if not EMBEDDING_SEQUENCE_FILE.is_file():
        raise FileNotFoundError(
            f"Distance-recovered sequence data not found: {EMBEDDING_SEQUENCE_FILE}"
        )
    if not POI_PROFILE.is_file():
        raise FileNotFoundError(f"POI profile not found: {POI_PROFILE}")

    sequence_data = np.load(EMBEDDING_SEQUENCE_FILE, allow_pickle=False)
    poi_sequences = sequence_data["poi_sequences"]
    sample_user_ids = sequence_data["user_ids"]
    sequence_data.close()
    user_pois: dict[int, set[int]] = {}
    for path in sorted(TRAIN_CLIENTS.glob("user_*.csv")):
        frame = pd.read_csv(path, usecols=["sample_id"])
        user_id = int(path.stem.split("_")[1])
        sample_ids = frame["sample_id"].to_numpy(dtype=np.int64)
        if np.any((sample_ids < 0) | (sample_ids >= len(poi_sequences))):
            raise ValueError(f"Invalid sample IDs for user {user_id}")
        if not np.all(sample_user_ids[sample_ids] == user_id):
            raise ValueError(f"Sequence/client user mismatch for user {user_id}")
        user_pois[user_id] = set(np.unique(poi_sequences[sample_ids]).tolist())
    if not user_pois:
        raise RuntimeError(f"No training client files found under {TRAIN_CLIENTS}")

    checkpoint_root = ROOT / "checkpoints" / "cpf_poi" / "distance_recovered_v2_g1e4"
    metadata = load_checkpoint_metadata("distance_recovered_v2_g1e4")
    client_ids = [int(user_id) for user_id in metadata["client_ids"]]
    assignments = torch.as_tensor(metadata["assignments"]).long()
    if assignments.numel() != len(client_ids) or set(client_ids) != set(user_pois):
        raise ValueError("Distance-run cluster assignments do not match training clients")
    client_cluster = {
        user_id: int(assignments[index])
        for index, user_id in enumerate(client_ids)
    }
    poi_users: dict[int, set[int]] = {}
    for user_id, pois in user_pois.items():
        for poi_id in pois:
            poi_users.setdefault(poi_id, set()).add(user_id)

    groups: dict[tuple[int, int, tuple[int, ...]], set[int]] = {}
    for poi_id, users in poi_users.items():
        present_clusters = sorted({client_cluster[user_id] for user_id in users})
        for left_cluster_index, left_cluster in enumerate(present_clusters):
            for right_cluster in present_clusters[left_cluster_index + 1:]:
                left_users = sorted(
                    user_id for user_id in users
                    if client_cluster[user_id] == left_cluster
                )
                right_users = sorted(
                    user_id for user_id in users
                    if client_cluster[user_id] == right_cluster
                )
                if len(left_users) < 2 or len(right_users) < 2:
                    continue
                selected_users = tuple(left_users[:2] + right_users[:2])
                groups.setdefault(
                    (left_cluster, right_cluster, selected_users),
                    set(),
                ).add(poi_id)

    eligible_groups = [
        (len(pois), key, sorted(pois))
        for key, pois in groups.items()
        if len(pois) >= 2
    ]
    if not eligible_groups:
        raise RuntimeError(
            "Could not find two shared POIs with two clients in each of two clusters"
        )
    _, (left_cluster, right_cluster, chosen), dense_pois = max(
        eligible_groups,
        key=lambda item: (item[0], -item[1][0], -item[1][1], item[1][2]),
    )
    dense_pois = dense_pois[:2]

    profile = pd.read_csv(POI_PROFILE).sort_values("poi_id").reset_index(drop=True)
    if max(dense_pois) >= len(profile):
        raise ValueError("Shared POI index exceeds the POI profile dimensions")
    poi_ids = [int(profile.iloc[index]["poi_id"]) for index in dense_pois]

    embeddings: dict[int, np.ndarray] = {}
    for user_id in chosen:
        checkpoint = checkpoint_root / "clients" / f"user_{user_id:03d}.pt"
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Personalized checkpoint missing: {checkpoint}")
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        state = payload.get("model_state_dict", payload)
        key = "representation.poi_embedding.embedding.weight"
        if key not in state:
            raise KeyError(f"POI embeddings missing from {checkpoint}")
        weights = state[key].detach().cpu().float().numpy()
        if max(dense_pois) >= weights.shape[0]:
            raise ValueError(f"POI embedding index exceeds checkpoint dimensions: {checkpoint}")
        embeddings[user_id] = weights[dense_pois]
        del weights, payload, state

    distance_matrices = []
    within_distances: list[float] = []
    across_distances: list[float] = []
    summary_rows = []
    for dense_poi, poi_id in zip(dense_pois, poi_ids):
        vectors = np.stack([embeddings[user_id][dense_pois.index(dense_poi)] for user_id in chosen])
        differences = vectors[:, None, :] - vectors[None, :, :]
        distances = np.linalg.norm(differences, axis=-1)
        distance_matrices.append(distances)
        within, across = [], []
        for row in range(len(chosen)):
            for column in range(row + 1, len(chosen)):
                target = within if client_cluster[chosen[row]] == client_cluster[chosen[column]] else across
                target.append(float(distances[row, column]))
        if not within or not across:
            raise RuntimeError("Selected clients lack within- or across-cluster pairs")
        within_distances.extend(within)
        across_distances.extend(across)
        summary_rows.append(
            {
                "poi_id": poi_id,
                "within_cluster_pairs": len(within),
                "within_cluster_mean_euclidean_distance": float(np.mean(within)),
                "across_cluster_pairs": len(across),
                "across_cluster_mean_euclidean_distance": float(np.mean(across)),
            }
        )

    fig, axes = plt.subplots(1, len(poi_ids), figsize=(6 * len(poi_ids), 5), squeeze=False)
    vmax = max(float(matrix.max()) for matrix in distance_matrices)
    image = None
    labels = [f"u{user_id} (C{client_cluster[user_id]})" for user_id in chosen]
    for axis, poi_id, distances in zip(axes[0], poi_ids, distance_matrices):
        image = axis.imshow(distances, cmap="viridis", vmin=0, vmax=vmax)
        axis.set_xticks(np.arange(len(chosen)), labels, rotation=35, ha="right")
        axis.set_yticks(np.arange(len(chosen)), labels)
        axis.set_title(f"POI {poi_id}")
        for row in range(len(chosen)):
            for column in range(len(chosen)):
                color = "black" if distances[row, column] > vmax * 0.55 else "white"
                axis.text(column, row, f"{distances[row, column]:.2f}", ha="center", va="center", color=color, fontsize=8)
        axis.set_xticks([1.5], minor=True)
        axis.set_yticks([1.5], minor=True)
        axis.grid(which="minor", color="white", linewidth=2)
    if image is None:
        raise RuntimeError("No POI embedding distance matrices were generated")
    colorbar_axis = fig.add_axes([0.92, 0.22, 0.02, 0.62])
    fig.colorbar(image, cax=colorbar_axis, label="Euclidean distance")
    fig.suptitle(
        "Same-POI embedding distances across clients "
        f"(clusters {left_cluster} and {right_cluster})"
    )
    fig.subplots_adjust(left=0.2, right=0.89, bottom=0.25, top=0.82, wspace=0.45)
    fig.savefig(FIGURES / "figure8_embedding_distances.png", dpi=220)
    plt.close(fig)

    pd.DataFrame(summary_rows).to_csv(
        PAPER_ANALYSIS / "embedding_distance_summary.csv",
        index=False,
    )
    pd.DataFrame(
        [
            {
                "position": index + 1,
                "user_id": user_id,
                "cluster_id": client_cluster[user_id],
            }
            for index, user_id in enumerate(chosen)
        ]
    ).to_csv(PAPER_ANALYSIS / "embedding_analysis_clients.csv", index=False)
    return {
        "clients": len(chosen),
        "poi_ids": poi_ids,
        "within_cluster_pairs": len(within_distances),
        "across_cluster_pairs": len(across_distances),
        "within_cluster_mean_distance": float(np.mean(within_distances)),
        "across_cluster_mean_distance": float(np.mean(across_distances)),
    }


def plot_checkpoint_runtime() -> pd.DataFrame:
    candidates = [
        ("CPF-POI clean", ROOT / "checkpoints" / "cpf_poi" / "clean_full", 15),
        ("CPF-POI distance", ROOT / "checkpoints" / "cpf_poi" / "distance_recovered_v2_g1e4", 15),
        ("CPF-POI random", ROOT / "checkpoints" / "cpf_poi" / "random_recovered_v2_g1e4", 15),
        ("FedAvg distance", ROOT / "checkpoints" / "fedavg" / "distance_recovered_v2", 15),
        ("FedAvg random", ROOT / "checkpoints" / "fedavg" / "random_recovered_v2", 15),
        ("Per-FedAvg distance", ROOT / "checkpoints" / "perfedavg" / "distance_recovered_v2", 15),
        ("Per-FedAvg random", ROOT / "checkpoints" / "perfedavg" / "random_recovered_v2", 15),
    ]
    rows = []
    for label, directory, final_round in candidates:
        first = directory / "round_001.pt"
        last = directory / f"round_{final_round:03d}.pt"
        if not first.is_file() or not last.is_file():
            continue
        elapsed = last.stat().st_mtime - first.stat().st_mtime
        if elapsed <= 0:
            raise ValueError(f"Invalid checkpoint timestamp interval for {label}")
        rows.append({"method": label, "rounds": final_round, "checkpoint_interval_minutes": elapsed / 60.0})
    if not rows:
        raise RuntimeError("No timestamped round checkpoints found for runtime analysis")

    frame = pd.DataFrame(rows)
    frame.to_csv(PAPER_ANALYSIS / "checkpoint_runtime_proxy.csv", index=False)
    fig, axis = plt.subplots(figsize=(10, 5))
    axis.bar(frame["method"], frame["checkpoint_interval_minutes"], color="#70AD47")
    axis.set_ylabel("Minutes between round 1 and final checkpoint")
    axis.set_title("Observed training-time proxy from checkpoint write timestamps")
    axis.tick_params(axis="x", rotation=25)
    axis.grid(axis="y", alpha=0.25)
    fig.text(0.5, 0.01, "Filesystem checkpoint intervals include idle time and are not a controlled hardware/runtime benchmark.", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(FIGURES / "figure11_checkpoint_runtime_proxy.png", dpi=220)
    plt.close(fig)
    return frame


def write_figure_coverage(embedding: dict[str, int | float] | None) -> None:
    rows = [
        ("5", "Generated", "GeoLife CDFs for Acc@1 and MRR under distance and random noise; available methods use the CPF local model"),
        ("6", "Not reproduced", "Paper Figure 6 is Gowalla-specific; no validated Gowalla experiment results are present"),
        ("7", "Generated", "Adaptive cluster-size distribution; cluster IDs treated as permutation-invariant"),
        ("8", "Generated", f"Same-POI Euclidean embedding distances within/across two clusters; stats={embedding or 'skipped'}"),
        ("9", "Partial", "K=5/10/15 and gamma=1e-2/1e-3/1e-4/1e-5 available; paper K=20 and gamma=1e-6 are missing"),
        ("10", "Partial", "Paper Figure 10 compares CPF-POI, FedAvg+Flashback, and FedAvg+GRU; only distance-noise level 1e4 exists locally and these baselines are absent"),
        ("11", "Proxy", "GeoLife filesystem checkpoint timestamp intervals; paper Figure 11 measures Gowalla aggregation/convergence time"),
        ("GeoLife cohort", "Variant", "124 train clients and 121 test clients, rather than the paper's 86 selected users"),
        ("Table III", "Compared", "Paper CPF-POI GeoLife values compared with local metrics; local test cohort differs (121 vs 86)"),
        ("Table IV", "Not reproduced", "Exact paper-selected client IDs are not encoded in the project"),
        ("Table V", "Partial", "Paper ablations use FedAvg/Per-FedAvg/CFL aggregation without clustering; the local no-clustering run is an individualized CPF variant, not those Table V rows"),
        ("Baseline coverage", "Partial", "FedAvg and Per-FedAvg use the CPF local model; paper's GRU/Flashback/DeepMove, CFL, PriRec, and PMF comparisons are absent"),
        ("CFL baseline", "Excluded", "Saved CFL assignments are highly imbalanced and include non-converged runs"),
    ]
    with (PAPER_ANALYSIS / "figure_coverage.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["paper_item", "status", "scope_note"])
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate existing experiment outputs and generate CPF-POI reproduction figures."
    )
    parser.add_argument(
        "--skip-embedding-analysis",
        action="store_true",
        help="Skip loading the sampled personalized client checkpoints for Figure 8.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    FIGURES.mkdir(parents=True, exist_ok=True)
    PAPER_ANALYSIS.mkdir(parents=True, exist_ok=True)
    for obsolete_path in (
        FIGURES / "figure5_client_cdf_acc1.png",
        FIGURES / "figure6_client_cdf_mrr.png",
        FIGURES / "figure8_embedding_similarity.png",
        PAPER_ANALYSIS / "embedding_similarity_summary.csv",
    ):
        if obsolete_path.exists():
            obsolete_path.unlink()

    loaded = validate_primary_results()
    summary = write_main_results(loaded)
    plot_geolife_cdfs(loaded)
    plot_main_metrics(loaded)
    plot_paper_table3_comparison(loaded)
    plot_ablation(loaded)
    plot_cluster_sizes()
    plot_hyperparameters()
    plot_noise_conditions(loaded)
    plot_recovery_diagnostics()
    embedding_stats = None if args.skip_embedding_analysis else plot_embedding_distances()
    runtime = plot_checkpoint_runtime()
    write_figure_coverage(embedding_stats)

    print(f"Validated experiments: {len(summary)}")
    print(f"Common evaluation population: {summary.iloc[0]['clients']} clients / {summary.iloc[0]['test_samples']} test samples")
    print(f"Figures and tables: {FIGURES}")
    print(f"Coverage report: {PAPER_ANALYSIS / 'figure_coverage.csv'}")
    print(f"Runtime points from checkpoint timestamps: {len(runtime)}")
    if embedding_stats:
        print(f"Embedding sample: {embedding_stats}")


if __name__ == "__main__":
    main()
