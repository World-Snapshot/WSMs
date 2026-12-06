#!/usr/bin/env python3
"""Build four-row overview sheets for the post-paper qualitative task bank."""

from __future__ import annotations

import json
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = PROJECT_ROOT.parent
TASK_LIST_PATH = REPO_ROOT / "assets/v1/data/task_list.json"
OUTPUT_ROOT = REPO_ROOT / "assets/v1/static/images/wsm_v1/results"
OUTPUT_MANIFEST = REPO_ROOT / "assets/v1/data/extended_qualitative_overviews.json"

ROWS_PER_SHEET = 4
CARD_WIDTH = 1350
CARD_HEIGHT = 386
ROW_GAP = 8
SHEET_HEIGHT = CARD_HEIGHT * ROWS_PER_SHEET + ROW_GAP * (ROWS_PER_SHEET - 1)

PARTS = (
    ("A · Estimation and reconstruction", "Extended Part I", "Estimation and Reconstruction"),
    ("B · Narrow visual generation", "Extended Part II", "Narrow Visual Generation"),
    ("C · Conditional control", "Extended Part III", "Conditional Control"),
    ("D · Inverse rendering", "Extended Part IV", "Inverse Rendering"),
)


def font(size: int, *, bold: bool = False):
    suffix = "-Bold" if bold else ""
    path = Path(f"/usr/share/fonts/truetype/dejavu/DejaVuSans{suffix}.ttf")
    try:
        return ImageFont.truetype(str(path), size=size)
    except OSError:
        return ImageFont.load_default()


def balanced_chunks(items: list[dict], maximum_size: int):
    """Split rows across the minimum number of sheets without a one-row tail."""
    sheet_count = math.ceil(len(items) / maximum_size)
    base_size, larger_sheet_count = divmod(len(items), sheet_count)
    start = 0
    for sheet_index in range(sheet_count):
        size = base_size + (1 if sheet_index < larger_sheet_count else 0)
        yield items[start : start + size]
        start += size


def render_cover(part_label: str, category: str, task_count: int, sheet_count: int, path: Path) -> None:
    canvas = Image.new("RGB", (CARD_WIDTH, SHEET_HEIGHT), "#f4f7fb")
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, 28, SHEET_HEIGHT), fill="#705785")
    draw.rectangle((28, 0, CARD_WIDTH, 22), fill="#2d6f9f")
    draw.text((96, 250), part_label, fill="#705785", font=font(54, bold=True))
    draw.text((96, 342), category, fill="#20384b", font=font(72, bold=True))
    draw.line((96, 455, CARD_WIDTH - 96, 455), fill="#9fb7cc", width=3)
    draw.text((96, 525), f"{task_count:,} qualitative tasks", fill="#2d6f9f", font=font(42, bold=True))
    draw.text(
        (96, 600),
        f"{sheet_count:,} overview sheets · up to {ROWS_PER_SHEET} rows each",
        fill="#4f5964",
        font=font(34),
    )
    draw.text(
        (96, SHEET_HEIGHT - 150),
        "Extended qualitative task bank",
        fill="#705785",
        font=font(30, bold=True),
    )
    canvas.save(path, format="WEBP", quality=90, method=6)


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
        cover_name = f"{slug}_cover.webp"
        render_cover(part_label, category, len(tasks), sheet_count, OUTPUT_ROOT / cover_name)
        manifest_items.append(
            {
                "asset": cover_name,
                "title": f"{part_label} · {category} · Overview",
                "part": part_label,
                "category": category,
                "kind": "cover",
            }
        )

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
                "figures_with_cover": sheet_count + 1,
            }
        )

    if sum(item["tasks"] for item in part_summaries) != 748:
        raise RuntimeError("Extended Part task counts do not cover the curated bank")
    if len(manifest_items) != 192:
        raise RuntimeError(f"Expected 192 extended figures, found {len(manifest_items)}")

    OUTPUT_MANIFEST.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "rows_per_task_sheet": ROWS_PER_SHEET,
                "parts": part_summaries,
                "counts": {
                    "tasks": 748,
                    "task_sheets": 188,
                    "part_covers": 4,
                    "figures": 192,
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
