"""Place detected figures into ruled-table cells when geometry agrees with OCR."""
from __future__ import annotations

import html
import re

import numpy as np


ROW_RE = re.compile(r"<tr>(.*?)</tr>", re.DOTALL | re.IGNORECASE)
CELL_RE = re.compile(r"<(td|th)([^>]*)>(.*?)</\1>", re.DOTALL | re.IGNORECASE)


def _groups(indices: np.ndarray) -> list[int]:
    groups = []
    for value in indices.tolist():
        if groups and value <= groups[-1][-1] + 1:
            groups[-1].append(value)
        else:
            groups.append([value])
    return [round(sum(group) / len(group)) for group in groups]


def _grid_boundaries(gray: np.ndarray, rows: int, columns: int) -> tuple[list[int], list[int]] | None:
    import cv2  # Only region mode needs OpenCV; page mode can run with base dependencies.
    height, width = gray.shape
    dark = cv2.threshold(gray, 180, 255, cv2.THRESH_BINARY_INV)[1]
    horizontal = cv2.morphologyEx(
        dark, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (max(20, width // 3), 1)),
    )
    vertical = cv2.morphologyEx(
        dark, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(20, height // 3))),
    )
    ys = _groups(np.flatnonzero(np.count_nonzero(horizontal, axis=1) >= width * .55))
    xs = _groups(np.flatnonzero(np.count_nonzero(vertical, axis=0) >= height * .55))
    y_margin, x_margin = max(3, round(height * .05)), max(3, round(width * .05))
    ys = [y for y in ys if y_margin < y < height - y_margin]
    xs = [x for x in xs if x_margin < x < width - x_margin]
    if len(ys) != rows - 1 or len(xs) != columns - 1:
        return None
    return [0, *ys, height], [0, *xs, width]


def _plain_text(cell_html: str) -> str:
    return " ".join(html.unescape(re.sub(r"<[^>]*>", " ", cell_html)).split())


def embed_table_figures(table_html: str, page_image, table_bbox: list[int],
                        figures: list[dict], asset_prefix: str) -> tuple[str, dict[str, dict]]:
    """Return updated HTML and exact row/column matches; leave uncertain figures out."""
    if not figures or not table_html.lstrip().lower().startswith("<table"):
        return table_html, {}
    row_matches = list(ROW_RE.finditer(table_html))
    if len(row_matches) < 2:
        return table_html, {}
    cells = [list(CELL_RE.finditer(row.group(1))) for row in row_matches]
    columns = len(cells[0])
    if columns < 2 or any(len(row) != columns for row in cells):
        return table_html, {}
    if any("rowspan" in cell.group(2).lower() or "colspan" in cell.group(2).lower()
           for row in cells for cell in row):
        return table_html, {}
    width, height = page_image.size
    left = max(0, int(table_bbox[0] * width / 1000))
    top = max(0, int(table_bbox[1] * height / 1000))
    right = min(width, int(table_bbox[2] * width / 1000))
    bottom = min(height, int(table_bbox[3] * height / 1000))
    if right <= left or bottom <= top:
        return table_html, {}
    crop = np.asarray(page_image.convert("L"))[top:bottom, left:right]
    boundaries = _grid_boundaries(crop, len(row_matches), columns)
    if boundaries is None:
        return table_html, {}
    y_bounds, x_bounds = boundaries
    replacements = []
    matches = {}
    occupied = set()
    for figure in figures:
        x1, y1, x2, y2 = figure["bbox_2d"]
        x1, x2 = x1 * width / 1000 - left, x2 * width / 1000 - left
        y1, y2 = y1 * height / 1000 - top, y2 * height / 1000 - top
        if x2 <= x1 or y2 <= y1:
            continue
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        row_index = next((i for i in range(len(y_bounds) - 1) if y_bounds[i] < cy < y_bounds[i + 1]), None)
        col_index = next((i for i in range(len(x_bounds) - 1) if x_bounds[i] < cx < x_bounds[i + 1]), None)
        if row_index is None or col_index is None or (row_index, col_index) in occupied:
            continue
        cell_box = (x_bounds[col_index], y_bounds[row_index], x_bounds[col_index + 1], y_bounds[row_index + 1])
        overlap = max(0, min(x2, cell_box[2]) - max(x1, cell_box[0])) * max(0, min(y2, cell_box[3]) - max(y1, cell_box[1]))
        if overlap / ((x2 - x1) * (y2 - y1)) < .75:
            continue
        cell = cells[row_index][col_index]
        if _plain_text(cell.group(3)):
            continue
        identifier = figure["image_id"]
        path = f"{asset_prefix.rstrip('/')}/{figure['filename']}"
        image = (f'<code>{html.escape(identifier)}</code><br>'
                 f'<img src="{html.escape(path, quote=True)}" '
                 f'alt="{html.escape(figure["description"], quote=True)}">')
        start = row_matches[row_index].start(1) + cell.start(3)
        end = row_matches[row_index].start(1) + cell.end(3)
        replacements.append((start, end, image))
        row_text = " | ".join(_plain_text(c.group(3)) for c in cells[row_index][1:])
        matches[identifier] = {"table_row": row_index + 1, "table_column": col_index + 1,
                               "row_text": row_text, "placement_source": "ruled_grid"}
        occupied.add((row_index, col_index))
    for start, end, value in sorted(replacements, reverse=True):
        table_html = table_html[:start] + value + table_html[end:]
    return table_html, matches
