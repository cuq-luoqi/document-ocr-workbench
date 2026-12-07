"""Inspect PP-DocLayoutV3 regions without running OCR.

Run from the repository root with the Demo virtual environment:
    .venv/Scripts/python.exe demo/layout_preview.py image1.png [image2.png ...]
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ["USERPROFILE"] = str(ROOT / ".runtime_home")
os.environ["PADDLE_PDX_CACHE_HOME"] = str(ROOT / ".runtime_cache")
os.environ["HF_HOME"] = str(ROOT / ".runtime_cache")
os.environ["MPLCONFIGDIR"] = str(ROOT / ".runtime_cache")

import numpy as np
import paddlex
from PIL import Image, ImageDraw

sys.path.insert(0, str(ROOT))
from evaluation_pipeline.layout_detect_paddlex import serialize_regions  # noqa: E402


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("Provide at least one image path")
    output = ROOT / "demo" / "out" / "layout_preview"
    output.mkdir(parents=True, exist_ok=True)
    model_dir = ROOT / ".runtime_cache" / "official_models" / "PP-DocLayoutV3"
    if not model_dir.is_dir():
        raise SystemExit(f"Missing layout model: {model_dir}")
    model = paddlex.create_model("PP-DocLayoutV3", model_dir=str(model_dir), device="cpu", threshold=0.3)
    for source_arg in sys.argv[1:]:
        source = Path(source_arg).resolve()
        with Image.open(source) as original:
            image = original.convert("RGB")
        result = list(model.predict(np.asarray(image)))[0]
        regions = serialize_regions(result, *image.size)
        drawn = image.copy()
        pen = ImageDraw.Draw(drawn)
        for index, region in enumerate(regions, 1):
            x1, y1, x2, y2 = region["bbox_2d"]
            box = (round(x1 * image.width / 1000), round(y1 * image.height / 1000),
                   round(x2 * image.width / 1000), round(y2 * image.height / 1000))
            color = "#1db88f" if region["task_type"] == "table" else "#ed8a32" if region["task_type"] == "figure" else "#268bdf"
            pen.rectangle(box, outline=color, width=3)
            pen.text((box[0] + 3, max(0, box[1] - 13)), f"{index} {region['task_type']}", fill=color)
        stem = source.stem
        drawn.save(output / f"{stem}_layout.png")
        (output / f"{stem}_regions.json").write_text(json.dumps(regions, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"{source.name}: {len(regions)} regions -> {output / (stem + '_layout.png')}")
        for index, region in enumerate(regions, 1):
            print(f"  {index:02d} {region['label']} / {region['task_type']} score={region['score']:.3f} box={region['bbox_2d']}")


if __name__ == "__main__":
    main()
