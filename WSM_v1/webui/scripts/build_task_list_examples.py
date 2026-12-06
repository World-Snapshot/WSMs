#!/usr/bin/env python3
"""Build one compact qualitative row per paper-evaluated Task List route."""

from __future__ import annotations

import importlib.util
import io
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = PROJECT_ROOT.parent
GALLERY_SCRIPT = (
    PROJECT_ROOT
    / "paper/evaluation/qualitative/scripts/build_expanded_galleries.py"
)
GALLERY_MANIFEST = (
    PROJECT_ROOT
    / "paper/evaluation/qualitative/manifests/expanded_galleries.manifest.json"
)
OUTPUT_ROOT = (
    REPO_ROOT / "assets/v1/static/images/wsm_v1/task_examples"
)
OUTPUT_INDEX = REPO_ROOT / "assets/v1/data/task_examples.json"
PUBLIC_ROOT = "assets/v1/static/images/wsm_v1/task_examples"
CURATED_CARD_ROOT = (
    PROJECT_ROOT / "debug/missing_qualitative_test8/task_list_cards"
)

PANEL_SIZE = 320
LABEL_HEIGHT = 34
GAP = 12
PADDING = 12
CANVAS_WIDTH = PADDING * 2 + PANEL_SIZE * 4 + GAP * 3
CANVAS_HEIGHT = PADDING * 2 + LABEL_HEIGHT + PANEL_SIZE


def load_gallery_module():
    spec = importlib.util.spec_from_file_location("wsm_expanded_galleries", GALLERY_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load {GALLERY_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    suffix = "Bold" if bold else ""
    path = Path(f"/usr/share/fonts/truetype/dejavu/DejaVuSans{('-' + suffix) if suffix else ''}.ttf")
    try:
        return ImageFont.truetype(str(path), size=size)
    except OSError:
        return ImageFont.load_default()


def task_id(record: dict) -> str:
    head = f"Channel_Head_{int(record['head_index']):06d}"
    graph = "custom" if str(record.get("head_label") or "").startswith("Custom") else "dense"
    return f"{graph}:{head}"


def panel_image(gallery, record: dict, key: str) -> Image.Image:
    image = gallery.load_reader_consistent_panel(record, key)
    if image is None:
        image = Image.new("RGB", (PANEL_SIZE, PANEL_SIZE), "#f1f3f5")
        draw = ImageDraw.Draw(image)
        message = "Not recorded"
        box = draw.textbbox((0, 0), message, font=font(16))
        draw.text(
            ((PANEL_SIZE - (box[2] - box[0])) / 2, (PANEL_SIZE - (box[3] - box[1])) / 2),
            message,
            fill="#687078",
            font=font(16),
        )
    image = image.convert("RGB").resize((PANEL_SIZE, PANEL_SIZE), Image.Resampling.LANCZOS)

    if key == "condition" and gallery.BASE.evidence_key(record) != "condition":
        context = gallery.BASE.load_panel_square(record, gallery.BASE.evidence_key(record))
        if context is not None:
            inset_size = 100
            context = context.convert("RGB").resize(
                (inset_size, inset_size), Image.Resampling.LANCZOS
            )
            inset = Image.new("RGB", (inset_size + 6, inset_size + 6), "white")
            inset.paste(context, (3, 3))
            image.paste(inset, (PANEL_SIZE - inset.width - 7, PANEL_SIZE - inset.height - 7))
    return image


def encoding_panel(gallery, record: dict) -> Image.Image:
    """Recreate the rightmost annotation/encoding panel from the paper row."""
    figure = gallery.plt.figure(figsize=(3.2, 3.2), dpi=100, facecolor="#f8fbff")
    axis = figure.add_axes([0.0, 0.0, 1.0, 1.0])
    axis.axis("off")
    axis.text(
        0.02,
        0.88,
        record.get("head_label", "Head {:06d}".format(record["head_index"])),
        ha="left",
        va="center",
        fontsize=8.7,
        fontweight="bold",
        fontfamily="serif",
        color="#111111",
    )
    axis.text(
        0.02,
        0.69,
        gallery.short_mapping(record),
        ha="left",
        va="center",
        fontsize=9.5,
        fontweight="bold",
        fontfamily="serif",
        color="#111111",
        wrap=True,
    )
    axis.text(
        0.02,
        0.52,
        gallery.metric_label(record),
        ha="left",
        va="center",
        fontsize=8.7,
        fontfamily="serif",
        color="#333333",
    )
    gallery.draw_encoding_legend(axis, str(record["task_type"]), record)
    axis.set_xlim(0.0, 1.0)
    axis.set_ylim(0.0, 1.0)
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=100, facecolor="#f8fbff")
    gallery.plt.close(figure)
    buffer.seek(0)
    with Image.open(buffer) as opened:
        return opened.convert("RGB").resize(
            (PANEL_SIZE, PANEL_SIZE), Image.Resampling.LANCZOS
        )


def render_row(gallery, record: dict, destination: Path) -> None:
    canvas = Image.new("RGB", (CANVAS_WIDTH, CANVAS_HEIGHT), "#f8fbff")
    draw = ImageDraw.Draw(canvas)
    label_font = font(17, bold=True)
    labels = ("Input", "Prediction", "Ground truth", "Encoding")
    keys = ("condition", "inference", "gt", "encoding")
    for index, (key, label) in enumerate(zip(keys, labels)):
        left = PADDING + index * (PANEL_SIZE + GAP)
        draw.text((left, PADDING + 3), label, fill="#20384b", font=label_font)
        panel = (
            encoding_panel(gallery, record)
            if key == "encoding"
            else panel_image(gallery, record, key)
        )
        top = PADDING + LABEL_HEIGHT
        canvas.paste(panel, (left, top))
        draw.rectangle(
            (left, top, left + PANEL_SIZE - 1, top + PANEL_SIZE - 1),
            outline="#7894aa",
            width=1,
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(destination, format="WEBP", quality=88, method=6)


def publish_curated_card(source: Path, destination: Path) -> None:
    """Publish a human-approved Task card without rebuilding its four panels."""
    with Image.open(source) as opened:
        card = opened.convert("RGB")
    destination.parent.mkdir(parents=True, exist_ok=True)
    card.save(destination, format="WEBP", quality=90, method=6)


def main() -> None:
    gallery = load_gallery_module()
    manifest = json.loads(GALLERY_MANIFEST.read_text(encoding="utf-8"))
    records = [
        record
        for part in manifest["parts"].values()
        for record in part["records"]
    ]
    index: dict[str, dict[str, str]] = {}
    for record in records:
        identifier = task_id(record)
        if identifier in index:
            raise RuntimeError(f"Duplicate qualitative task: {identifier}")
        filename = identifier.replace(":", "_") + ".webp"
        destination = OUTPUT_ROOT / filename
        render_row(gallery, record, destination)
        index[identifier] = {
            "asset": f"{PUBLIC_ROOT}/{filename}",
            "alt": (
                f"Qualitative evaluation for {identifier}: input, prediction, "
                "ground truth, and encoding annotation"
            ),
            "source": "paper",
        }

    if len(index) != 131:
        raise RuntimeError(
            f"Expected 131 paper qualitative tasks before curated cards, found {len(index)}"
        )

    # Only top-level cards have passed human review. Deliberately ignore the
    # candidates/, needs_review/, and excluded/ subdirectories so every task
    # remains listed while unsuitable images remain unpublished.
    for source in sorted(CURATED_CARD_ROOT.glob("Task_*.png")):
        try:
            head_index = int(source.stem.rsplit("_", 1)[1])
        except (IndexError, ValueError) as error:
            raise RuntimeError(f"Invalid curated Task card name: {source}") from error
        identifier = f"dense:Channel_Head_{head_index:06d}"
        filename = identifier.replace(":", "_") + ".webp"
        publish_curated_card(source, OUTPUT_ROOT / filename)
        index[identifier] = {
            "asset": f"{PUBLIC_ROOT}/{filename}",
            "alt": (
                f"Qualitative evaluation for {identifier}: input, prediction, "
                "ground truth, and encoding annotation"
            ),
            "source": "curated",
        }

    OUTPUT_INDEX.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_INDEX.write_text(
        json.dumps(index, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {len(index)} qualitative task rows to {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()
