#!/usr/bin/env python3
"""Build four-row overview sheets for the post-paper qualitative task bank."""

from __future__ import annotations

import json
import math
from pathlib import Path

from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = PROJECT_ROOT.parent
TASK_LIST_PATH = REPO_ROOT / "assets/v1/data/task_list.json"
OUTPUT_ROOT = REPO_ROOT / "assets/v1/static/images/wsm_v1/results"
OUTPUT_MANIFEST = REPO_ROOT / "assets/v1/data/extended_qualitative_overviews.json"

ROWS_PER_SHEET = 4
CARD_WIDTH = 1350
CARD_HEIGHT = 386
ROW_GAP = 8

PARTS = (
    ("A · Estimation and reconstruction", "Extended Part I", "Estimation and Reconstruction"),
    ("B · Narrow visual generation", "Extended Part II", "Narrow Visual Generation"),
    ("C · Conditional control", "Extended Part III", "Conditional Control"),
    ("D · Inverse rendering", "Extended Part IV", "Inverse Rendering"),
)


def balanced_chunks(items: list[dict], maximum_size: int):
    """Split rows across the minimum number of sheets without a one-row tail."""
    sheet_count = math.ceil(len(items) / maximum_size)
    base_size, larger_sheet_count = divmod(len(items), sheet_count)
    start = 0
    for sheet_index in range(sheet_count):
        size = base_size + (1 if sheet_index < larger_sheet_count else 0)
        yield items[start : start + size]
        start += size


def render_sheet(tasks: list[dict], path: Path) -> None:
    sheet_height = CARD_HEIGHT * len(tasks) + ROW_GAP * (len(tasks) - 1)
    canvas = Image.new("RGB", (CARD_WIDTH, sheet_height), "#eef2f6")
    for row_index, task in enumerate(tasks):
        asset = REPO_ROOT / task["qualitative_example"]["asset"]
        with Image.open(asset) as opened:
            card = opened.convert("RGB")
        if card.size != (CARD_WIDTH, CARD_HEIGHT):
            raise RuntimeError(f"Unexpected task-card size {card.size}: {asset}")
        top = row_index * (CARD_HEIGHT + ROW_GAP)
        canvas.paste(card, (0, top))
    canvas.save(path, format="WEBP", quality=90, method=6)


def main() -> None:
    payload = json.loads(TASK_LIST_PATH.read_text(encoding="utf-8"))
    curated = [
        task
        for task in payload["tasks"]
        if (task.get("qualitative_example") or {}).get("source") == "curated"
    ]
    if len(curated) != 748:
        raise RuntimeError(f"Expected 748 curated qualitative tasks, found {len(curated)}")

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    manifest_items: list[dict] = []
    part_summaries: list[dict] = []

    for interface, part_label, category in PARTS:
        tasks = sorted(
            (task for task in curated if task["interface"] == interface),
            key=lambda task: (task["graph"], task["head_index"]),
        )
        sheet_count = math.ceil(len(tasks) / ROWS_PER_SHEET)
        slug = part_label.lower().replace(" ", "_")
        for sheet_index, sheet_tasks in enumerate(
            balanced_chunks(tasks, ROWS_PER_SHEET), start=1
        ):
            filename = f"{slug}_sheet_{sheet_index:03d}.webp"
            render_sheet(sheet_tasks, OUTPUT_ROOT / filename)
            manifest_items.append(
                {
                    "asset": filename,
                    "title": f"{part_label} · {category} ({sheet_index}/{sheet_count})",
                    "part": part_label,
                    "category": category,
                    "kind": "task_sheet",
                    "tasks": [task["id"] for task in sheet_tasks],
                }
            )

        part_summaries.append(
            {
                "part": part_label,
                "category": category,
                "tasks": len(tasks),
                "task_sheets": sheet_count,
                "figures": sheet_count,
            }
        )

    if sum(item["tasks"] for item in part_summaries) != 748:
        raise RuntimeError("Extended Part task counts do not cover the curated bank")
    if len(manifest_items) != 188:
        raise RuntimeError(f"Expected 188 extended figures, found {len(manifest_items)}")

    OUTPUT_MANIFEST.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "rows_per_task_sheet": ROWS_PER_SHEET,
                "parts": part_summaries,
                "counts": {
                    "tasks": 748,
                    "task_sheets": 188,
                    "figures": 188,
                },
                "items": manifest_items,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {len(manifest_items)} extended qualitative figures")


if __name__ == "__main__":
    main()
