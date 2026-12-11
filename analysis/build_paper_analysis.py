from pathlib import Path
import re
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path.cwd()
RESULTS = ROOT / "results"
OUT = RESULTS / "paper_analysis"
FIGURES = OUT / "figures"

MANIFEST = OUT / "experiment_manifest.csv"
REGISTRY = OUT / "experiment_registry.csv"


def parse_summary(path):
    text = path.read_text(encoding="utf-8", errors="replace")
    result = {}

    # Parse simple key: numeric_value lines
    aliases = {
        "clients_evaluated": "clients_evaluated",
        "total_test_samples": "total_test_samples",
        "micro_loss": "micro_loss",
        "micro_acc_at_1": "micro_acc_at_1",
        "micro_acc_at_5": "micro_acc_at_5",
        "micro_mrr": "micro_mrr",
        "macro_loss": "macro_loss",
        "macro_acc_at_1": "macro_acc_at_1",
        "macro_acc_at_5": "macro_acc_at_5",
        "macro_mrr": "macro_mrr",
    }

    for line in text.splitlines():
        match = re.match(
            r"\s*([A-Za-z_@0-9]+)\s*:\s*"
            r"([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*$",
            line,
        )
        if match:
            key, value = match.groups()
            if key in aliases:
                result[aliases[key]] = float(value)

    # Parse summaries with Micro average / Macro average sections
    sections = re.split(
        r"(?im)^\s*(Micro average|Macro average):\s*$", text
    )

    for i in range(1, len(sections) - 1, 2):
        section = sections[i].lower()
        body = sections[i + 1]
        prefix = "micro" if section.startswith("micro") else "macro"

        for metric, suffix in [
            ("Loss", "loss"),
            ("Acc@1", "acc_at_1"),
            ("Acc@5", "acc_at_5"),
            ("MRR", "mrr"),
        ]:
            match = re.search(
                rf"(?im)^\s*{re.escape(metric)}\s*:\s*"
                rf"([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)",
                body,
            )
            if match:
                result[f"{prefix}_{suffix}"] = float(match.group(1))

    return result


def infer_method(path):
    name = str(path).lower()

    for method in [
        "cpf_poi",
        "perfedavg",
        "fedavg",
        "cfl",
        "flashback",
        "deepmove",
        "prirec",
        "pmf",
    ]:
        if method in name:
            return method

    return "unknown"


def infer_condition(path):
    name = str(path).lower()

    if "clean" in name and "noisy" not in name and "recover" not in name:
        return "clean"
    if "distance" in name:
        return "distance"
    if "random" in name:
        return "random"

    return "unspecified"


def default_status(path):
    condition = infer_condition(path)

    if condition == "clean":
        return "candidate_clean"

    return "quarantine_pending_rebuild"


def main():
    if not RESULTS.exists():
        raise SystemExit(
            f"Cannot find {RESULTS}. "
            "Run this script from the project root."
        )

    OUT.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)

    # Preserve previously assigned statuses and notes.
    previous = {}

    if MANIFEST.exists():
        old = pd.read_csv(MANIFEST).fillna("")

        for _, row in old.iterrows():
            previous[str(row.get("summary_path", ""))] = {
                "status": str(row.get("status", "")),
                "notes": str(row.get("notes", "")),
            }

    rows = []

    for path in sorted(RESULTS.rglob("*summary*.txt")):
        if OUT in path.parents:
            continue

        metrics = parse_summary(path)

        if not metrics:
            continue

        relative_path = path.relative_to(ROOT).as_posix()
        old = previous.get(relative_path, {})

        status = old.get("status") or default_status(path)
        notes = old.get("notes") or (
            "Clean result: verify evaluation protocol before inclusion."
            if status == "candidate_clean"
            else (
                "Historical noisy/recovered result. "
                "Do not use in final tables until validated."
            )
        )

        row = {
            "experiment_id": path.stem,
            "summary_path": relative_path,
            "method_inferred_from_path": infer_method(path),
            "condition_inferred_from_path": infer_condition(path),
            "status": status,
            "notes": notes,
        }

        row.update(metrics)
        rows.append(row)

    if not rows:
        raise SystemExit(
            "No *summary*.txt files with recognized metrics "
            "were found under results/."
        )

    df = pd.DataFrame(rows)

    df.to_csv(REGISTRY, index=False, encoding="utf-8-sig")

    manifest_columns = [
        "experiment_id",
        "summary_path",
        "method_inferred_from_path",
        "condition_inferred_from_path",
        "status",
        "notes",
    ]

    df[manifest_columns].to_csv(
        MANIFEST,
        index=False,
        encoding="utf-8-sig",
    )

    # Only explicitly approved experiments appear in final figures.
    included = df[
        df["status"].astype(str).str.lower().eq("include")
    ].copy()

    metrics_to_plot = [
        "micro_acc_at_1",
        "micro_acc_at_5",
        "micro_mrr",
        "macro_acc_at_1",
        "macro_acc_at_5",
        "macro_mrr",
    ]

    for metric in metrics_to_plot:
        if metric not in included.columns:
            continue

        plot_data = included[included[metric].notna()].copy()

        if plot_data.empty:
            continue

        plot_data["label"] = (
            plot_data["method_inferred_from_path"]
            + " | "
            + plot_data["condition_inferred_from_path"]
            + " | "
            + plot_data["experiment_id"]
        )

        fig, ax = plt.subplots(
            figsize=(max(9, len(plot_data) * 1.1), 5.5)
        )

        ax.bar(plot_data["label"], plot_data[metric])
        ax.set_ylabel(metric.replace("_", " "))
        ax.set_title(f"CPF-POI comparison — {metric}")
        ax.tick_params(axis="x", labelrotation=60)

        fig.tight_layout()
        fig.savefig(FIGURES / f"{metric}.png", dpi=200)
        plt.close(fig)

    print(f"Experiment registry: {REGISTRY}")
    print(f"Editable manifest:   {MANIFEST}")
    print(f"Figures folder:      {FIGURES}")
    print(f"Summaries indexed:   {len(df)}")
    print(f"Approved experiments: {len(included)}")

    if included.empty:
        print(
            "\nNo final figures generated yet.\n"
            "Review experiment_manifest.csv and change status "
            "to 'include' only for validated experiments."
        )


if __name__ == "__main__":
    main()