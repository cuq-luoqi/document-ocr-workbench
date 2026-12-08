"""Resumable image descriptions from page context and extracted image crops.

Run from the repository root:
  .venv/Scripts/python.exe demo/image_descriptions.py --manifest demo/out/books/<id>_images.json
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import html
import io
import json
import os
import re
import time
import urllib.request
from pathlib import Path
from PIL import Image

PROMPT_VERSION = "image-vision-caption-v5"
SUMMARY_PROMPT_VERSION = "page-context-summary-v1"
DEFAULT_MODEL = os.environ.get("DOC_OCR_CAPTION_MODEL") or os.environ.get("DOC_OCR_MODEL", "longwayxu/xiaomi-ocr-0:bf16")
OLLAMA_URL = os.environ.get("DOC_OCR_CAPTION_URL", "http://127.0.0.1:11434").rstrip("/")

SUMMARY_SCHEMA = {"type": "object", "properties": {
    "topic": {"type": "string"}, "summary": {"type": "string"}},
    "required": ["topic", "summary"]}

SUMMARY_PROMPT = """你负责概括一页技术文档的文字上下文，不会收到图片。只根据给出的 OCR 原文，
指出本页主要讨论的主题，以及图或表在文档中大致用于说明什么。不要猜测图片中具体画了什么；
不要引入原文没有的专业名称或结论。summary 用简短的一段中文，最多 180 个汉字。
只返回符合 JSON schema 的对象。"""

SYSTEM_PROMPT = """你只观察提供的局部图片，用一句中文描述能直接看清的图形轮廓、线条或填充。
文档摘要只帮助你理解这是哪类图片，不要复述摘要、表格标题或参数。
不要猜测看不清的字母、数值、厚度或三维结构。不要输出 JSON 或解释。"""


def _atomic_text(path: Path, value: str) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(value, encoding="utf-8")
    temp.replace(path)


def _plain(text: str) -> str:
    return " ".join(html.unescape(re.sub(r"<[^>]*>", " ", text)).split())


def _page_markdown(markdown: str, page: int) -> str:
    marker = f"<!-- page {page} -->"
    if marker not in markdown:
        return markdown if "<!-- page " not in markdown else ""
    tail = markdown.split(marker, 1)[1]
    return re.split(r"<!-- page \d+ -->", tail, maxsplit=1)[0]


def _page_text(markdown: str, page: int) -> str:
    source = _page_markdown(markdown, page)
    source = re.sub(r"<img\b[^>]*>|!\[[^]]*\]\([^)]*\)", "", source)
    return _plain(source)


def _ollama_chat(payload: dict, url: str, *, parse_json: bool = True) -> tuple[dict | str, dict]:
    request = urllib.request.Request(url + "/api/chat", json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                                     headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(request, timeout=180) as response:
        raw = json.load(response)
    result = json.loads(raw["message"]["content"]) if parse_json else raw["message"]["content"]
    timing = {"total_ms": round(raw.get("total_duration", 0) / 1_000_000),
              "load_ms": round(raw.get("load_duration", 0) / 1_000_000),
              "prompt_tokens": raw.get("prompt_eval_count"), "output_tokens": raw.get("eval_count")}
    return result, timing


def _request_page_summary(page_text: str, model: str, url: str) -> tuple[dict, dict]:
    # A small vision model sometimes ends a schema-constrained reply inside a JSON
    # string. Retry once with a shorter input, then use only the OCR text as context.
    for limit, budget in ((2600, 512), (1000, 512)):
        payload = {"model": model, "messages": [
            {"role": "system", "content": SUMMARY_PROMPT},
            {"role": "user", "content": "本页 OCR 原文：\n" + page_text[:limit]}],
            "format": SUMMARY_SCHEMA, "stream": False, "think": False, "keep_alive": "10m",
            "options": {"temperature": 0, "num_predict": budget, "num_ctx": 4096}}
        try:
            result, timing = _ollama_chat(payload, url)
            if not isinstance(result, dict) or not isinstance(result.get("summary"), str) or not result["summary"].strip():
                raise ValueError("page context model returned an empty summary")
            if not isinstance(result.get("topic"), str):
                raise ValueError("page context model returned an invalid topic")
            return {"topic": result["topic"].strip()[:120], "summary": result["summary"].strip()[:300]}, timing
        except (json.JSONDecodeError, ValueError, TypeError, KeyError) as exc:
            last_error = str(exc)
    return {"topic": "", "summary": page_text[:180], "status": "ocr_text_fallback",
            "error": last_error}, {}


def _context(markdown: str, item: dict, page_summary: dict | None = None) -> dict:
    page_markdown = _page_markdown(markdown, item["page"])
    position = page_markdown.find(item["image_id"])
    headers = []
    if position >= 0:
        table_start = page_markdown.rfind("<table", 0, position)
        table_end = page_markdown.find("</table>", position)
        if table_start >= 0 and table_end >= 0:
            first_row = re.search(r"<tr>(.*?)</tr>", page_markdown[table_start:table_end], flags=re.DOTALL)
            if first_row:
                headers = [_plain(value) for value in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", first_row.group(1), flags=re.DOTALL)]
    page_text = _page_text(markdown, item["page"])
    if item.get("row_text"):
        nearby = item["row_text"][:500]
    else:
        nearby = page_text[:1500]
    context = {
        "image_id": item["image_id"],
        "page": item["page"],
        "table_row": item.get("table_row"),
        "table_column": item.get("table_column"),
        "detected_context": item.get("description", "")[:300],
        "row_or_nearby_text": nearby,
        "page_topic": (page_summary or {}).get("topic", ""),
        "page_summary": (page_summary or {}).get("summary", ""),
    }
    if item.get("row_text"):
        clean_headers = [name.split("\\(", 1)[0].strip() or name for name in headers]
        context["column_header"] = clean_headers[item["table_column"] - 1] if clean_headers and item.get("table_column") and item["table_column"] <= len(clean_headers) else None
        context["same_row_column_names"] = [name for index, name in enumerate(clean_headers, 1)
                                             if index != item.get("table_column")]
        title = item.get("description", "").split("邻近标题原文：", 1)
        context["table_title"] = title[1] if len(title) == 2 else None
    else:
        context["page_text_excerpt"] = page_text[:800]
    return context


def _vision_image(image_bytes: bytes) -> str:
    with Image.open(io.BytesIO(image_bytes)) as image:
        if max(image.size) <= 1024:
            return base64.b64encode(image_bytes).decode("ascii")
        image.thumbnail((1024, 1024))
        output = io.BytesIO()
        image.convert("RGB").save(output, format="JPEG", quality=85)
        return base64.b64encode(output.getvalue()).decode("ascii")


def _request_description(item: dict, context: dict, model: str, url: str,
                         image_bytes: bytes) -> tuple[dict, dict]:
    if context.get("table_row") and context.get("table_column"):
        title = context.get("table_title") or "该页表格"
        column = context.get("column_header") or "图片"
        opening = f"这张图片位于第{context['page']}页《{title}》第{context['table_row']}行第{context['table_column']}列的“{column}”单元格，"
        names = [name for name in context.get("same_row_column_names", []) if name][:4]
        purpose = (f"用于将本行的{ '、'.join(names) }等参数与该图形对应。" if names
                   else "用于对应并说明同一行的文字内容。")
    else:
        opening = f"这张图片位于第{context['page']}页，"
        topic = context.get("page_topic") or "本页文字"
        purpose = f"用于辅助说明本页关于{topic}的内容。"
    summary = context.get("page_summary", "")[:180]
    location = (f"第{context['table_row']}行“{context.get('column_header') or '图片'}”单元格"
                if context.get("table_row") else f"第{context['page']}页")
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"文档背景：{summary} 图片位置：{location}。"
             "任务：只描述这张局部小图的可见图形，说明轮廓由哪些简单形状组成、内部有无填充、周围有无标注线。"
             "不要复述文档背景或列名，不要猜字母、数值、尺寸或三维结构。用一句中文回答。",
             "images": [_vision_image(image_bytes)]},
        ],
        "stream": False,
        "think": False,
        "keep_alive": "10m",
        "options": {"temperature": 0, "num_predict": 150, "num_ctx": 8192},
    }
    visual, timing = _ollama_chat(payload, url, parse_json=False)
    if not isinstance(visual, str) or not visual.strip():
        raise ValueError("vision model returned an empty observation")
    visual = " ".join(visual.split()).strip("。 ")[:180]
    raw_visual = visual
    unsupported_depth = any(word in visual for word in ("三维", "立体", "圆柱体", "侧壁", "顶面", "底面"))
    needs_review = len(visual) < 10 or unsupported_depth or any(word in visual for word in ("看不清", "无法确定"))
    if unsupported_depth:
        visible = [word for word in ("斜线填充", "填充", "标注线", "尺寸线") if word in visual]
        visible = [word for word in visible if word != "填充" or "斜线填充" not in visible]
        visual = "图中可见几何示意" + ("，以及" + "和".join(visible) if visible else "")
    evidence = [value for value in [context.get("table_title"), context.get("column_header"),
                                    *context.get("same_row_column_names", [])[:4]] if value]
    result = {"image_id": item["image_id"], "context": summary,
              "visual_content": visual, "description": opening + visual + "；" + purpose,
              "evidence": evidence, "status": "needs_review" if needs_review else "complete"}
    if unsupported_depth:
        result["raw_visual_content"] = raw_visual
    return result, timing


def _strip_legacy_description_sections(markdown: str) -> str:
    """Remove caption sections written by earlier Demo versions."""
    return re.sub(r"\n*<!-- image-descriptions:\d+:start -->.*?<!-- image-descriptions:\d+:end -->",
                  "", markdown, flags=re.DOTALL)


def describe_manifest(manifest_path: Path, markdown_path: Path | None = None,
                      *, model: str = DEFAULT_MODEL, url: str = OLLAMA_URL,
                      progress=None, before_image=None) -> dict:
    manifest_path = Path(manifest_path)
    markdown_path = Path(markdown_path or manifest_path.with_name(manifest_path.name.removesuffix("_images.json") + ".md"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    original_markdown = markdown_path.read_text(encoding="utf-8")
    markdown = _strip_legacy_description_sections(original_markdown)
    if markdown != original_markdown:
        _atomic_text(markdown_path, markdown)
    items = manifest["images"]
    page_summaries = manifest.setdefault("page_summaries", {})
    counts = {"total": len(items), "completed": 0, "cached": 0, "failed": 0,
              "summaries": 0, "summaries_cached": 0}
    for page in sorted({item["page"] for item in items}):
        page_text = _page_text(markdown, page)
        summary_key = hashlib.sha256(json.dumps({"prompt": SUMMARY_PROMPT_VERSION, "model": model,
                                                 "text": page_text[:2600]}, ensure_ascii=False,
                                                sort_keys=True).encode("utf-8")).hexdigest()
        saved = page_summaries.get(str(page), {})
        if saved.get("cache_key") == summary_key and saved.get("summary"):
            counts["summaries_cached"] += 1
            continue
        if before_image:
            before_image()
        if page_text:
            result, timing = _request_page_summary(page_text, model, url)
        else:
            result, timing = {"topic": "", "summary": "本页未识别出可用文字。"}, {}
        page_summaries[str(page)] = {**result, "cache_key": summary_key, "model": model,
                                     "prompt_version": SUMMARY_PROMPT_VERSION, "timing": timing}
        counts["summaries"] += 1
        _atomic_text(manifest_path, json.dumps(manifest, ensure_ascii=False, indent=2))
    for item in items:
        started = time.monotonic()
        key = None
        try:
            context = _context(markdown, item, page_summaries[str(item["page"])])
            image_bytes = Path(item["path"]).read_bytes()
            key_data = json.dumps({"prompt": PROMPT_VERSION, "model": model, "context": context,
                                   "image_sha256": hashlib.sha256(image_bytes).hexdigest()},
                                  ensure_ascii=False, sort_keys=True).encode("utf-8")
            key = hashlib.sha256(key_data).hexdigest()
            old = item.get("caption", {})
            if old.get("cache_key") == key and old.get("status") in {"complete", "insufficient_context", "needs_review"}:
                counts["cached"] += 1
                counts["completed"] += 1
            else:
                if before_image:
                    before_image()
                result, timing = _request_description(item, context, model, url, image_bytes)
                item["caption"] = {**result, "model": model, "prompt_version": PROMPT_VERSION,
                                   "cache_key": key, "timing": timing}
                counts["completed"] += 1
                item["caption"]["elapsed_ms"] = round((time.monotonic() - started) * 1000)
                _atomic_text(manifest_path, json.dumps(manifest, ensure_ascii=False, indent=2))
        except Exception as exc:
            item["caption"] = {"status": "error", "error": str(exc), "model": model,
                               "prompt_version": PROMPT_VERSION, "cache_key": key,
                               "elapsed_ms": round((time.monotonic() - started) * 1000)}
            counts["failed"] += 1
            _atomic_text(manifest_path, json.dumps(manifest, ensure_ascii=False, indent=2))
        if progress:
            progress({**counts, "current": item["image_id"]})
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate grounded descriptions for saved OCR images")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--manifest", type=Path)
    source.add_argument("--all", type=Path, help="Process all *_images.json manifests in this directory")
    parser.add_argument("--markdown", type=Path)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--url", default=OLLAMA_URL)
    args = parser.parse_args()
    paths = [args.manifest] if args.manifest else sorted(args.all.glob("*_images.json"))
    for manifest in paths:
        result = describe_manifest(manifest, args.markdown if args.manifest else None,
                                   model=args.model, url=args.url,
                                   progress=lambda state: print(json.dumps(state, ensure_ascii=False), flush=True))
        print(json.dumps({"manifest": str(manifest), **result}, ensure_ascii=False))


if __name__ == "__main__":
    main()
