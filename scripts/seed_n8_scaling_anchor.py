"""Seed the N=8 anchor for the N-scaling figure from existing main runs."""
from __future__ import annotations

import csv
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = REPO_ROOT / "outputs" / "server_paper" / "by_method"
OUTPUT_DIR = REPO_ROOT / "outputs" / "server_n_qubit_scaling" / "N8" / "ising_dt030"
METHODS = ("baseline", "residual_onestep", "gms_rfc")
TASK = "ising_dt030"
SEED = 0


def _seed0_records(method: str) -> list[dict[str, str]]:
    path = SOURCE_ROOT / method / TASK / "sweep_records.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8", newline="") as handle:
        return [row for row in csv.DictReader(handle) if int(row["seed"]) == SEED]


def _seed0_summary_item(method: str) -> tuple[dict, dict]:
    path = SOURCE_ROOT / method / TASK / "sweep_summary.json"
    if not path.exists():
        raise FileNotFoundError(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    config = payload["config"]
    if int(config.get("n_qubits", -1)) != 8:
        raise ValueError(f"Expected n_qubits=8 in {path}, got {config.get('n_qubits')}")
    for item in payload["results"]:
        if item["method"] == method and int(item["seed"]) == SEED:
            return config, item
    raise ValueError(f"No seed {SEED} summary item for {method} in {path}")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, str]] = []
    summary_items: list[dict] = []
    config: dict | None = None
    for method in METHODS:
        records.extend(_seed0_records(method))
        method_config, item = _seed0_summary_item(method)
        config = method_config if config is None else config
        summary_items.append(item)

    records_path = OUTPUT_DIR / "sweep_records.csv"
    if not records:
        raise RuntimeError("No N=8 anchor records found")
    with records_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    summary_path = OUTPUT_DIR / "sweep_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "config": config,
                "task_label": TASK,
                "results": summary_items,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {records_path}")
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()
