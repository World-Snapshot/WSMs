#!/usr/bin/env python3
"""Build the compact, public task inventory used by the project page."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = PROJECT_ROOT.parent
CONFIG_ROOT = PROJECT_ROOT / "configs"
OUTPUT_PATH = REPO_ROOT / "assets/v1/data/task_list.json"
DESCRIPTIONS_PATH = REPO_ROOT / "assets/v1/data/task_descriptions.json"
EXAMPLES_PATH = REPO_ROOT / "assets/v1/data/task_examples.json"

SOURCES = {
    "dense": CONFIG_ROOT / "wsg_v1_modalities_dense.json",
    "sparse": CONFIG_ROOT / "wsg_v1_modalities_sparse.json",
    "custom": CONFIG_ROOT / "wsg_v1_modalities_custom.json",
}
REGISTRY_PATH = CONFIG_ROOT / "wsm_v1_recommended_dense_channel_heads.json"

INTERFACE_LABELS = {
    "estimation_or_reconstruction": "A · Estimation and reconstruction",
    "conditional_control+narrow_generation": "B · Narrow visual generation",
    "conditional_control": "C · Conditional control",
    "inverse_rendering": "D · Inverse rendering",
}


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def main() -> None:
    registry = read_json(REGISTRY_PATH)
    descriptions = read_json(DESCRIPTIONS_PATH)
    examples = read_json(EXAMPLES_PATH) if EXAMPLES_PATH.is_file() else {}
    trained_dense = {int(entry["head_index"]) for entry in registry["entries"]}
    expected_dense = int(registry["counts"]["entries"])
    if len(trained_dense) != expected_dense:
        raise RuntimeError(
            f"Dense registry declares {expected_dense} entries, found {len(trained_dense)}"
        )

    tasks: list[dict] = []
    for graph, source_path in SOURCES.items():
        graph_entries = read_json(source_path)["wsg_v1"]
        for head_name, entry in graph_entries.items():
            head_index = int(head_name.rsplit("_", 1)[1])
            task_type = str(entry.get("task_type", ""))
            if task_type not in INTERFACE_LABELS:
                # Keep the inventory honest if a future config introduces a fifth path.
                interface = f"Other · {task_type or 'Unspecified'}"
            else:
                interface = INTERFACE_LABELS[task_type]

            trained = (
                head_index in trained_dense
                if graph == "dense"
                else bool(entry.get("recommended_checkpoint"))
            )
            task_id = f"{graph}:{head_name}"
            tasks.append(
                {
                    "id": task_id,
                    "head": head_name,
                    "head_index": head_index,
                    "graph": graph,
                    "task_type": task_type,
                    "interface": interface,
                    "condition": str(entry.get("condition", "")),
                    "input": str(
                        entry.get("condition_description")
                        or entry.get("condition")
                        or "Unspecified input"
                    ),
                    "target": str(entry.get("target", "")),
                    "output": str(
                        entry.get("target_description")
                        or entry.get("target")
                        or "Unspecified output"
                    ),
                    "trained": trained,
                    "description": descriptions.get(task_id),
                    "qualitative_example": examples.get(task_id),
                }
            )

    tasks.sort(key=lambda item: (item["graph"], item["head_index"]))
    graph_counts = Counter(task["graph"] for task in tasks)
    trained_graph_counts = Counter(task["graph"] for task in tasks if task["trained"])
    task_ids = {task["id"] for task in tasks}
    description_ids = set(descriptions)
    if description_ids != task_ids:
        missing = sorted(task_ids - description_ids)
        extra = sorted(description_ids - task_ids)
        raise RuntimeError(
            f"Task descriptions must exactly cover the inventory: "
            f"missing={missing[:5]}, extra={extra[:5]}"
        )
    unknown_examples = sorted(set(examples) - task_ids)
    if unknown_examples:
        raise RuntimeError(f"Unknown qualitative task examples: {unknown_examples[:5]}")
    for task_id, example in examples.items():
        if set(example) != {"asset", "alt", "source"}:
            raise RuntimeError(f"Invalid qualitative example fields for {task_id}")
        if example["source"] not in {"paper", "curated"}:
            raise RuntimeError(f"Invalid qualitative example source for {task_id}")
        asset = REPO_ROOT / str(example["asset"])
        if not asset.is_file():
            raise FileNotFoundError(f"Missing qualitative example for {task_id}: {asset}")
    required_description_fields = {"task", "commentary", "applications"}
    for task_id, description in descriptions.items():
        if set(description) != required_description_fields:
            raise RuntimeError(f"Invalid description fields for {task_id}")
        if not all(isinstance(value, str) and value.strip() for value in description.values()):
            raise RuntimeError(f"Empty description field for {task_id}")
    payload = {
        "schema_version": 1,
        "sources": {
            graph: str(path.relative_to(REPO_ROOT)) for graph, path in SOURCES.items()
        },
        "trained_dense_registry": str(REGISTRY_PATH.relative_to(REPO_ROOT)),
        "description_source": str(DESCRIPTIONS_PATH.relative_to(REPO_ROOT)),
        "qualitative_example_source": str(EXAMPLES_PATH.relative_to(REPO_ROOT)),
        "counts": {
            "declared": len(tasks),
            "trained": sum(task["trained"] for task in tasks),
            "qualitative_examples": sum(bool(task["qualitative_example"]) for task in tasks),
            "by_graph": dict(graph_counts),
            "trained_by_graph": dict(trained_graph_counts),
        },
        "tasks": tasks,
    }

    if payload["counts"]["declared"] != 3056:
        raise RuntimeError(
            f"Expected 3,056 declared routes, found {payload['counts']['declared']}"
        )
    if payload["counts"]["trained_by_graph"].get("dense") != 1148:
        raise RuntimeError("Expected exactly 1,148 frozen trained dense Heads")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, separators=(",", ":"))
        handle.write("\n")

    print(
        f"Wrote {OUTPUT_PATH}: {payload['counts']['declared']} declared, "
        f"{payload['counts']['trained']} trained/checkpoint-backed"
    )


if __name__ == "__main__":
    main()
