#!/usr/bin/env python3
"""Document workbench — local model-backed web app and static server.

Uses the repository requirements and optional PaddleX for region detection.
Run:
    python3 server.py --port 8787
"""

from __future__ import annotations

import argparse
import base64
import importlib.util
import json
import mimetypes
import io
import re
from contextlib import closing
import math
import os
import sys
import threading
import time
import uuid
import urllib.request
import urllib.parse
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from batch import start as start_batch, status as batch_status
from image_descriptions import (describe_manifest, DEFAULT_MODEL as CAPTION_MODEL,
                                OLLAMA_URL as CAPTION_URL, PROMPT_VERSION as CAPTION_PROMPT_VERSION)

from postprocess.image_ids import document_id as make_document_id, valid_image_filename
STATIC = ROOT / "static"
BOOK_TMP = ROOT / "out" / "books"
BATCH_ROOT = ROOT / "out" / "batches"

CAPTION_RE = re.compile(r"^(?:图(?:片|表)?\s*\w[\w.－-]*|(?:fig(?:ure)?|image)\.?\s*\w[\w.－-]*)\s*[:：.、-]?\s*\S+", re.IGNORECASE)


def image_context(textpage, bounds, page_size):
    """Use nearby PDF text, preferring a printed figure caption below the image."""
    left, bottom, right, top = bounds
    width, height = page_size
    for start in range(0, 125, 25):
        bands = ((max(0, bottom - start - 25), max(0, bottom - start)),
                 (min(height, top + start), min(height, top + start + 25)))
        for low, high in bands:
            if high <= low:
                continue
            lines = textpage.get_text_bounded(0, low, width, high).splitlines()
            for line in lines:
                caption = " ".join(line.split())
                if CAPTION_RE.match(caption):
                    return caption[:240], "caption"
    low, high = max(0, bottom - 70), min(height, top + 70)
    nearby = [" ".join(line.split()) for line in textpage.get_text_bounded(0, low, width, high).splitlines()]
    nearby = [line for line in nearby if len(line) >= 8]
    if nearby:
        return "图片附近原文：" + nearby[0][:200], "nearby_text"
    return "未找到可提取的图片说明文字", "no_text"

MAX_BODY = 80 * 1024 * 1024  # 80 MB (PDF books)

LOCAL_MODEL_URL = os.environ.get("DOC_OCR_LOCAL_URL", "http://127.0.0.1:8000/v1").strip()
LOCAL_MODEL = os.environ.get("DOC_OCR_MODEL", "SeerRay-Lab/Xiaomi-OCR-0").strip()

_MCP_MODULE = None
_MCP_LOCK = threading.Lock()


def mcp_pipeline():
    """Load the shared Skill implementation so Demo and MCP use the same transforms."""
    global _MCP_MODULE
    with _MCP_LOCK:
        return _load_mcp_pipeline()


def _load_mcp_pipeline():
    global _MCP_MODULE
    if _MCP_MODULE is None:
        source = ROOT.parent / "skills" / "document-ocr" / "mcp_ocr_server.py"
        spec = importlib.util.spec_from_file_location("document_ocr_mcp_pipeline", source)
        if spec is None or spec.loader is None:
            raise RuntimeError("Could not load the shared document OCR MCP pipeline")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _MCP_MODULE = module
    return _MCP_MODULE


def validate_request(req):
    """Reject malformed API input before opening a stream or launching a job."""
    if not isinstance(req, dict):
        raise ValueError("request body must be a JSON object")
    for key in ("task", "prompt", "fields", "question", "mode", "image_base64",
                "image_mime", "image_name", "pdf_base64", "pdf_name", "folder_path"):
        if key in req and not isinstance(req[key], str):
            raise ValueError(f"{key} must be a string")
    for key, low, high in (("max_tokens", 1, 16384), ("concurrency", 1, 32),
                           ("dpi", 36, 300), ("max_pages", 1, 10000)):
        if key not in req or (key == "max_pages" and req[key] is None):
            continue
        value = req[key]
        if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
            raise ValueError(f"{key} must be an integer between {low} and {high}")
    if "temperature" in req:
        value = req["temperature"]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 2:
            raise ValueError("temperature must be a number between 0 and 2")
    if "task" in req:
        req["task"] = req["task"].strip().lower()
        if req["task"] not in {"document", "kie", "vqa"}:
            raise ValueError("task must be document, kie, or vqa")
    return req


def region_runtime_status():
    """Check installed layout dependencies without loading the model or downloading weights."""
    dependencies = {"paddle": "PaddlePaddle", "paddlex": "PaddleX", "numpy": "NumPy",
                    "PIL": "Pillow", "cv2": "OpenCV", "shapely": "Shapely"}
    missing = [name for module, name in dependencies.items()
               if importlib.util.find_spec(module) is None]
    return {"available": not missing, "missing": missing}


def model_health():
    """Probe the configured model; a running demo alone does not imply inference is ready."""
    mcp = mcp_pipeline()
    base = mcp._local_url(LOCAL_MODEL_URL)
    base = base.removesuffix("/chat/completions").rstrip("/")
    url = base + ("/models" if base.endswith("/v1") else "/v1/models")
    with urllib.request.urlopen(url, timeout=3) as response:
        models = json.load(response).get("data", [])
    ready = any(model.get("id") == LOCAL_MODEL for model in models)
    return {"ready": ready, "model": LOCAL_MODEL,
            "error": "" if ready else "Configured model is not listed by the inference server"}


# The Demo owns HTTP and job storage only. Inference, counters and device
# inspection all run in the same execute_tool() used by the MCP transport.
JOBS: dict[str, dict] = {}
JOBS_LOCK = threading.Lock()
DESCRIPTION_JOBS: dict[str, dict] = {}
DESCRIPTION_LOCK = threading.Lock()
DESCRIPTION_SLOT = threading.Lock()


def _caption_model_available() -> bool:
    try:
        with urllib.request.urlopen(CAPTION_URL + "/api/tags", timeout=3) as response:
            models = json.load(response).get("models", [])
        return any(row.get("name") == CAPTION_MODEL for row in models)
    except Exception:
        return False


def describe_batch_images(manifest_path: Path, markdown_path: Path, progress) -> dict:
    if not _caption_model_available():
        raise RuntimeError(f"图片描述模型 {CAPTION_MODEL} 未在 Ollama 中找到")
    with DESCRIPTION_SLOT:
        def wait_for_ocr():
            while mcp_pipeline().active_calls():
                time.sleep(1)
        return describe_manifest(manifest_path, markdown_path, model=CAPTION_MODEL,
                                 progress=progress, before_image=wait_for_ocr)


def description_status(jid: str) -> dict | None:
    with DESCRIPTION_LOCK:
        value = DESCRIPTION_JOBS.get(jid)
        if value:
            return dict(value)
    manifest_path = BOOK_TMP / f"{jid}_images.json"
    if not manifest_path.is_file():
        return None
    items = json.loads(manifest_path.read_text(encoding="utf-8")).get("images", [])
    completed = sum(item.get("caption", {}).get("status") in {"complete", "insufficient_context", "needs_review"} for item in items)
    failed = sum(item.get("caption", {}).get("status") == "error" for item in items)
    status = "done" if completed == len(items) else "partial" if failed else "interrupted"
    return {"status": status, "total": len(items), "completed": completed, "failed": failed,
            "result_path": str(BOOK_TMP / f"{jid}.md")}


def start_description_job(jid: str) -> dict:
    manifest_path = BOOK_TMP / f"{jid}_images.json"
    markdown_path = BOOK_TMP / f"{jid}.md"
    if not manifest_path.is_file() or not markdown_path.is_file():
        return {"status": "unavailable", "reason": "saved images or Markdown missing"}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    total = len(manifest.get("images", []))
    if not total:
        return {"status": "empty", "total": 0}
    if not _caption_model_available():
        return {"status": "unavailable", "reason": f"Caption model {CAPTION_MODEL} is not installed"}
    with DESCRIPTION_LOCK:
        prior = DESCRIPTION_JOBS.get(jid)
        if prior and prior["status"] in {"queued", "running"}:
            return dict(prior)
        state = {"status": "queued", "total": total, "completed": 0, "failed": 0,
                 "model": CAPTION_MODEL, "result_path": str(markdown_path)}
        DESCRIPTION_JOBS[jid] = state

    def run():
        with DESCRIPTION_SLOT:
            with DESCRIPTION_LOCK:
                DESCRIPTION_JOBS[jid]["status"] = "running"
            try:
                def progress(counts):
                    with DESCRIPTION_LOCK:
                        DESCRIPTION_JOBS[jid].update(counts)
                def wait_for_ocr():
                    while mcp_pipeline().active_calls():
                        time.sleep(1)
                counts = describe_manifest(manifest_path, markdown_path, model=CAPTION_MODEL,
                                           progress=progress, before_image=wait_for_ocr)
                with DESCRIPTION_LOCK:
                    DESCRIPTION_JOBS[jid].update(counts, status="partial" if counts["failed"] else "done")
                if job_get(jid):
                    job_update(jid, description_status="partial" if counts["failed"] else "done")
            except Exception as exc:
                with DESCRIPTION_LOCK:
                    DESCRIPTION_JOBS[jid].update(status="error", error=str(exc))
                if job_get(jid):
                    job_update(jid, description_status="error")
    threading.Thread(target=run, daemon=True).start()
    return state


def job_get(jid):
    with JOBS_LOCK:
        job = JOBS.get(jid)
        return dict(job) if job else None


def job_update(jid, **values):
    with JOBS_LOCK:
        JOBS.setdefault(jid, {}).update(values)


def demo_arguments(req, mode="page"):
    task = req.get("task", "document")
    if not req.get("image_base64"):
        raise ValueError("image is required")
    args = {"image_base64": req["image_base64"], "max_tokens": req.get("max_tokens", 4096),
            "model_url": LOCAL_MODEL_URL, "model": LOCAL_MODEL, "temperature": req.get("temperature", 0.0)}
    if task == "kie":
        args["fields"] = [x.strip() for x in req.get("fields", "").replace("，", ",").replace("\n", ",").split(",") if x.strip()]
        return "kie_image", args
    if task == "vqa":
        if not req.get("question", "").strip():
            raise ValueError("请输入关于图像内容的问题")
        args["question"] = req["question"]
        return "vqa_image", args
    args.update(mode=mode, prompt=req.get("prompt"), concurrency=req.get("concurrency"))
    return "ocr_image", args


def demo_result(outcome):
    if not outcome["ok"]:
        return {"error": outcome["error"], "monitor": outcome.get("monitor")}
    result, monitor = outcome["result"], outcome["monitor"]
    if "markdown" in result:
        content = result["markdown"]
    elif "answer" in result:
        content = result["answer"]
    else:
        content = json.dumps(result["json"] if result.get("json") is not None else result, ensure_ascii=False, indent=2)
    return {"content": content, "model": LOCAL_MODEL, "usage": result.get("usage", {}),
            "latency_ms": monitor["elapsed_ms"], "monitor": monitor,
            "regions": result.get("region_results", []), "image_assets": result.get("image_assets", []),
            "layout_ms": result.get("layout_ms", 0),
            "concurrency": result.get("concurrency", mcp_pipeline().CONCURRENCY),
            "pages": result.get("pages"), "blank_pages": result.get("blank_pages", 0), "warning": result.get("warning", "")}


def run_book_job(jid, pdf_path, source_name, max_tokens, max_pages, dpi, concurrency, prompt, mode):
    try:
        _run_book_job(jid, pdf_path, source_name, max_tokens, max_pages, dpi, concurrency, prompt, mode)
    except Exception as exc:
        job_update(jid, status="error", error=str(exc))


def _run_book_job(jid, pdf_path, source_name, max_tokens, max_pages, dpi, concurrency, prompt, mode):
    pages_dir = BOOK_TMP / jid / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)
    job_update(jid, pages_dir=str(pages_dir), status="running", page_log=[])

    def observe(state):
        counts = state["progress_counts"]
        rendered = counts.get("pipeline/rendered_pages", {})
        recognized = counts.get("pipeline/recognized_pages", {})
        phase = "render" if any(s["stage"] == "render_pdf" for s in state["active_stages"]) else "ocr"
        job_update(jid, monitor=state, total=rendered.get("total", 0), done=recognized.get("completed", 0),
                   phase=phase, elapsed_ms=state["elapsed_ms"])

    def on_render(page, png):
        (pages_dir / f"p{page:04d}.png").write_bytes(png)

    def on_page(page, result):
        job = job_get(jid)
        log = job.get("page_log", []) + [{"page": page, "ok": result["ok"], "ms": result["ms"],
                                         "chars": len(result["text"]), "error": result["error"],
                                         "img": f"/api/book/{jid}/page/{page}"}]
        job_update(jid, page_log=sorted(log, key=lambda row: row["page"]),
                   usage=mcp_pipeline().merge_usage(job.get("usage", {}), result["usage"]))

    args = {"pdf_path": str(pdf_path), "max_tokens": max_tokens, "max_pages": max_pages, "dpi": dpi,
            "concurrency": concurrency, "prompt": prompt, "mode": mode, "keep_partial": True,
            "model_url": LOCAL_MODEL_URL, "model": LOCAL_MODEL}
    if mode == "region":
        doc_id = make_document_id(source_name, pdf_path.read_bytes())
        args.update(assets_dir=str(BOOK_TMP / f"{jid}_images"), asset_prefix=f"{jid}_images",
                    document_id=doc_id, source_name=source_name)
        job_update(jid, document_id=doc_id)
    outcome = mcp_pipeline().execute_tool("ocr_pdf", args, observe=observe,
                                         cancelled=lambda: (job_get(jid) or {}).get("cancel", False),
                                         on_render=on_render, on_page=on_page)
    if (job_get(jid) or {}).get("cancel"):
        job_update(jid, status="cancelled", monitor=outcome.get("monitor"))
    elif outcome["ok"]:
        result = demo_result(outcome)
        out_path = BOOK_TMP / f"{jid}.md"
        out_path.write_text(result["content"], encoding="utf-8")
        if mode == "region":
            (BOOK_TMP / f"{jid}_images.json").write_text(
                json.dumps({"document_id": doc_id, "source_name": source_name,
                            "images": result["image_assets"]}, ensure_ascii=False, indent=2), encoding="utf-8")
        has_descriptions = mode == "region" and bool(result["image_assets"])
        job_update(jid, status="error" if result["warning"] else "done", error=result["warning"],
                   markdown=result["content"], result_path=str(out_path), usage=result["usage"],
                   elapsed_ms=result["latency_ms"], monitor=result["monitor"],
                   description_status="queued" if has_descriptions else None)
        if has_descriptions:
            description = start_description_job(jid)
            if description["status"] == "unavailable":
                job_update(jid, description_status="unavailable")
    else:
        job_update(jid, status="error", error=outcome["error"], monitor=outcome.get("monitor"))


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(STATIC), **kwargs)

    def log_message(self, fmt, *args):
        sys.stderr.write("[demo] %s - %s\n" % (self.address_string(), fmt % args))

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/api/health":
            health = {"region": region_runtime_status()}
            try:
                health.update(model_health())
            except Exception as exc:
                health.update(ready=False, model=LOCAL_MODEL, error=str(exc))
            return self._json(200, health)
        if path == "/api/runtime":
            return self._json(200, mcp_pipeline().runtime_status(LOCAL_MODEL_URL, LOCAL_MODEL, verbose=True))
        if path.startswith("/api/batch/"):
            result = batch_status(path.rsplit("/", 1)[-1], BATCH_ROOT)
            return self._json(200, result) if result else self._json(404, {"error": "批处理任务不存在"})
        if path.startswith("/api/descriptions/"):
            jid = path.rsplit("/", 1)[-1]
            if not re.fullmatch(r"[0-9a-f]{12}", jid):
                return self._json(400, {"error": "invalid job ID"})
            result = description_status(jid)
            if not result:
                return self._json(404, {"error": "description job not found"})
            return self._json(200, result)
        if path in ("/", "/index.html"):
            self.path = "/index.html"
            return super().do_GET()
        if path.startswith("/api/book/"):
            # /api/book/<id> | /api/book/<id>/raw | /api/book/<id>/page/<n>
            parts = path.strip("/").split("/")
            # ["api","book", id, ...]
            if len(parts) >= 4 and parts[3] == "raw":
                return self._book_raw(parts[2])
            if len(parts) >= 5 and parts[3] == "page":
                return self._book_page(parts[2], parts[4])
            return self._book_status(path)
        if path.startswith("/api/asset/"):
            return self._serve_asset(path)
        return super().do_GET()

    def _serve_file_from(self, root: Path, rel: str, label: str):
        rel = rel.split("?", 1)[0]
        base = root.resolve()
        fp = (base / rel).resolve()
        if not str(fp).startswith(str(base) + os.sep) and fp != base:
            self.send_error(403, "forbidden")
            return
        if not fp.is_file():
            self.send_error(404, f"{label} not found")
            return
        ctype = mimetypes.guess_type(str(fp))[0] or "application/octet-stream"
        data = fp.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _book_status(self, path: str):
        # /api/book/<id>
        jid = path.rsplit("/", 1)[-1]
        job = job_get(jid)
        if not job:
            self._json(404, {"error": "job not found"})
            return
        # do not ship full markdown on every poll
        public = {k: v for k, v in job.items() if k != "markdown"}
        public["has_markdown"] = bool(job.get("markdown"))
        self._json(200, public)

    def _book_raw(self, jid: str):
        job = job_get(jid)
        if not job:
            self._json(404, {"error": "job not found"})
            return
        md = job.get("markdown") or ""
        self._json(200, {
            "id": jid,
            "status": job.get("status"),
            "markdown": md,
            "chars": len(md),
            "elapsed_ms": job.get("elapsed_ms"),
            "asset_prefix": f"{jid}_images", "asset_base": f"/api/asset/{jid}",
        })

    def _serve_asset(self, path: str):
        parts = path.split("/")
        if len(parts) != 5 or parts[:3] != ["", "api", "asset"]:
            return self.send_error(404)
        _, _, _, jid, encoded_filename = parts
        filename = urllib.parse.unquote(encoded_filename)
        if not re.fullmatch(r"[0-9a-f]{12}", jid) or not (valid_image_filename(filename) or re.fullmatch(r"page-\d{3}-image-\d{3}\.png", filename)):
            return self.send_error(400)
        fp = BOOK_TMP / f"{jid}_images" / filename
        if not fp.is_file():
            return self.send_error(404)
        data = fp.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "image/png")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _book_page(self, jid: str, page_s: str):
        job = job_get(jid)
        if not job:
            self.send_error(404, "job not found")
            return
        try:
            n = int(page_s)
        except ValueError:
            self.send_error(400, "bad page")
            return
        pages_dir = job.get("pages_dir")
        if not pages_dir:
            self.send_error(404, "no pages yet")
            return
        fp = Path(pages_dir) / f"p{n:04d}.png"
        if not fp.is_file():
            self.send_error(404, "page not found")
            return
        data = fp.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "image/png")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "max-age=3600")
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        if path == "/api/export":
            return self._handle_export()
        if path == "/api/ocr":
            return self._handle_run()
        if path == "/api/ocr/stream":
            return self._handle_run(stream=True)
        if path == "/api/parse/regions":
            return self._handle_run(mode="region")
        if path == "/api/parse/regions/stream":
            return self._handle_run(stream=True, mode="region")
        if path == "/api/book":
            return self._handle_book_start()
        if path == "/api/pdf/images":
            return self._handle_pdf_images()
        if path == "/api/batch":
            req = self._read_json()
            if req is None:
                return
            try:
                result = start_batch(req.get("folder_path", ""), BATCH_ROOT, LOCAL_MODEL_URL, LOCAL_MODEL,
                                     req.get("max_tokens", 4096), mcp_pipeline().execute_tool,
                                     describe_batch_images, mode=req.get("mode", "region"), caption_model=CAPTION_MODEL,
                                     caption_version=CAPTION_PROMPT_VERSION)
                return self._json(200, result)
            except Exception as exc:
                return self._json(400, {"error": str(exc)})
        if path.startswith("/api/descriptions/") and path.endswith("/start"):
            jid = path.split("/")[-2]
            if not re.fullmatch(r"[0-9a-f]{12}", jid):
                return self._json(400, {"error": "invalid job ID"})
            result = start_description_job(jid)
            return self._json(200 if result["status"] != "unavailable" else 409, result)
        if path.startswith("/api/book/") and path.endswith("/cancel"):
            jid = path.split("/")[-2]
            if not job_get(jid):
                return self._json(404, {"error": "job not found"})
            job_update(jid, cancel=True)
            self._json(200, {"ok": True})
            return
        self.send_error(404, "not found")

    def _handle_export(self):
        """Serve an attachment over HTTP, including in browsers without blob downloads."""
        try:
            length = int(self.headers.get("Content-Length") or 0)
            if not 0 < length <= MAX_BODY:
                raise ValueError("invalid export size")
            form = urllib.parse.parse_qs(self.rfile.read(length).decode("utf-8"), max_num_fields=4)
            content = form.get("content", [""])[0]
            extension = form.get("format", ["md"])[0]
            if not content or extension not in {"md", "json"}:
                raise ValueError("export requires content and md/json format")
        except (ValueError, UnicodeDecodeError) as exc:
            return self._json(400, {"error": str(exc)})
        data = content.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Disposition", f'attachment; filename="document-ocr-result.{extension}"')
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _read_json(self) -> dict | None:
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        if length <= 0 or length > MAX_BODY:
            self._json(400, {"error": "invalid or missing Content-Length"})
            return None
        body = self.rfile.read(length)
        try:
            return validate_request(json.loads(body))
        except (ValueError, UnicodeDecodeError) as exc:
            self._json(400, {"error": str(exc)})
            return None

    def _handle_run(self, stream=False, mode="page"):
        req = self._read_json()
        if req is None:
            return
        try:
            name, args = demo_arguments(req, mode)
        except ValueError as exc:
            return self._json(400, {"error": str(exc)})
        asset_id = uuid.uuid4().hex[:12] if mode == "region" and name == "ocr_image" else None
        if asset_id:
            try:
                source_bytes = base64.b64decode(req["image_base64"].split(",", 1)[-1], validate=True)
            except (ValueError, base64.binascii.Error) as exc:
                return self._json(400, {"error": f"invalid image base64: {exc}"})
            source_name = req.get("image_name") or "image"
            doc_id = make_document_id(source_name, source_bytes)
            args.update(assets_dir=str(BOOK_TMP / f"{asset_id}_images"),
                        asset_prefix=f"{asset_id}_images", document_id=doc_id,
                        source_name=source_name)
        def finish(outcome):
            result = demo_result(outcome)
            if asset_id and outcome["ok"]:
                BOOK_TMP.mkdir(parents=True, exist_ok=True)
                result_path = BOOK_TMP / f"{asset_id}.md"
                result_path.write_text(result["content"], encoding="utf-8")
                (BOOK_TMP / f"{asset_id}_images.json").write_text(
                    json.dumps({"document_id": doc_id, "source_name": source_name,
                                "images": result["image_assets"]}, ensure_ascii=False, indent=2), encoding="utf-8")
                result.update(save_dir=str(BOOK_TMP), result_path=str(result_path),
                              document_id=doc_id, asset_prefix=f"{asset_id}_images",
                              asset_base=f"/api/asset/{asset_id}")
                if result["image_assets"]:
                    description = start_description_job(asset_id)
                    result.update(description_job=asset_id, description_status=description["status"])
            return result
        if not stream:
            outcome = mcp_pipeline().execute_tool(name, args)
            return self._json(200 if outcome["ok"] else 502, finish(outcome))

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.connection.settimeout(10)
        condition, finished, disconnected = threading.Condition(), threading.Event(), threading.Event()
        pending, outcome = None, None

        def observe(state):
            nonlocal pending
            with condition:
                pending = state  # One latest snapshot: a slow browser cannot grow a queue.
                condition.notify()

        def run():
            nonlocal outcome
            try:
                outcome = mcp_pipeline().execute_tool(name, args, observe=observe, cancelled=disconnected.is_set)
            finally:
                finished.set()
                with condition:
                    condition.notify()

        def send(event, data):
            self.wfile.write(f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode())
            self.wfile.flush()

        threading.Thread(target=run, daemon=True).start()
        try:
            while True:
                with condition:
                    if pending is None and not finished.is_set():
                        condition.wait(5)
                    state, pending = pending, None
                if state and not finished.is_set():
                    send("progress", state)
                if finished.is_set():
                    result = finish(outcome)
                    if result.get("monitor"):
                        send("progress", result["monitor"])
                    send("done" if outcome["ok"] else "error", result)
                    break
                finished.wait(.5)  # At most two intermediate browser updates per second.
        except (OSError, TimeoutError):
            disconnected.set()

    def _handle_book_start(self):
        req = self._read_json()
        if req is None:
            return

        model = LOCAL_MODEL
        max_tokens = int(req.get("max_tokens") or 4096)
        max_pages = req.get("max_pages")
        max_pages = int(max_pages) if max_pages else None
        dpi = int(req.get("dpi") or 150)
        mode = (req.get("mode") or "page").strip().lower()
        if mode not in {"page", "region"}:
            self._json(400, {"error": "PDF mode must be page or region"})
            return
        prompt = req.get("prompt")
        # Bound nested region OCR fan-out as well as page-level concurrency.
        concurrency = min(mcp_pipeline().CONCURRENCY, int(req.get("concurrency") or 2))
        pdf_b64 = req.get("pdf_base64") or ""
        pdf_name = (req.get("pdf_name") or "book.pdf").strip()

        # resolve PDF source
        try:
            if pdf_b64.startswith("data:"):
                try:
                    _, b64 = pdf_b64.split(",", 1)
                    pdf_b64 = b64
                except ValueError:
                    self._json(400, {"error": "malformed data URL"})
                    return
                pdf_path = self._save_upload(pdf_b64, pdf_name)
            elif pdf_b64:
                pdf_path = self._save_upload(pdf_b64, pdf_name)
            else:
                self._json(400, {"error": "provide pdf_base64"})
                return
        except Exception as e:  # noqa: BLE001
            self._json(400, {"error": f"PDF save failed: {e}"})
            return

        sys.stderr.write(f"[book] start source={pdf_name} size={pdf_path.stat().st_size} model={model} max_pages={max_pages} conc={concurrency}\n")

        jid = uuid.uuid4().hex[:12]
        job_update(
            jid,
            status="queued",
            total=0,
            done=0,
            current=0,
            model=model,
            source=pdf_name,
            created=int(time.time()),
            cancel=False,
            concurrency=concurrency,
        )
        th = threading.Thread(
            target=run_book_job,
            args=(jid, pdf_path, pdf_name, max_tokens, max_pages, dpi, concurrency, prompt, mode),
            daemon=True,
        )
        th.start()
        self._json(200, {"id": jid, "source": pdf_name, "concurrency": concurrency, "mode": mode})

    def _handle_pdf_images(self):
        """Save embedded raster images and their nearby printed PDF captions."""
        req = self._read_json()
        if req is None:
            return
        try:
            import pypdfium2 as pdfium
            from PIL import Image
            encoded = (req.get("pdf_base64") or "").split(",", 1)[-1]
            raw = base64.b64decode(encoded, validate=True)
            if not raw.startswith(b"%PDF"):
                raise ValueError("请上传有效的 PDF 文件")
            items = []
            job_id = uuid.uuid4().hex[:12]
            task_dir = BOOK_TMP / job_id
            images_dir = task_dir / "images"
            with pdfium.PdfDocument(raw) as doc:
                if len(doc) > 100:
                    raise ValueError("图片提取最多支持 100 页 PDF")
                images_dir.mkdir(parents=True, exist_ok=True)
                (task_dir / "source.pdf").write_bytes(raw)
                for page_no in range(len(doc)):
                    with closing(doc[page_no]) as page:
                        with closing(page.get_textpage()) as textpage:
                            page_size = page.get_size()
                            for obj in page.get_objects(filter=[pdfium.raw.FPDF_PAGEOBJ_IMAGE]):
                                with closing(obj):
                                    image = obj.get_bitmap().to_pil().convert("RGB")
                                    if image.width < 64 or image.height < 64:
                                        continue
                                    if len(items) >= 30:
                                        raise ValueError("单次最多提取 30 张图片，请拆分 PDF")
                                    caption, source_type = image_context(textpage, obj.get_bounds(), page_size)
                                    image.thumbnail((1200, 1200), Image.Resampling.LANCZOS)
                                    output = io.BytesIO()
                                    image.save(output, format="JPEG", quality=88, optimize=True)
                                    picture = output.getvalue()
                                    number = len(items) + 1
                                    filename = f"page-{page_no + 1:03d}-image-{number:03d}.jpg"
                                    (images_dir / filename).write_bytes(picture)
                                    items.append({"page": page_no + 1, "index": number,
                                                  "image": "data:image/jpeg;base64," + base64.b64encode(picture).decode(),
                                                  "filename": filename, "description": caption,
                                                  "source_type": source_type})
            report = "\n\n".join(f"## 第 {item['page']} 页 · 图片 {item['index']}\n\n"
                                  f"![{item['description']}](images/{item['filename']})\n\n"
                                  f"说明来源：{item['source_type']}\n\n{item['description']}" for item in items)
            (task_dir / "images.md").write_text(report or "未找到符合条件的内嵌图片。\n", encoding="utf-8")
            manifest = [{key: value for key, value in item.items() if key != "image"} for item in items]
            (task_dir / "images.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
            self._json(200, {"images": items, "save_dir": str(task_dir), "report_path": str(task_dir / "images.md")})
        except Exception as exc:
            self._json(400, {"error": str(exc)})

    def _save_upload(self, b64: str, name: str) -> Path:
        try:
            data = base64.b64decode(b64, validate=True)
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(f"invalid base64: {e}") from e
        BOOK_TMP.mkdir(parents=True, exist_ok=True)
        safe = os.path.basename(name) or "book.pdf"
        fp = BOOK_TMP / f"upload_{uuid.uuid4().hex[:8]}_{safe}"
        fp.write_bytes(data)
        return fp

    def _json(self, status: int, obj: dict):
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(data)

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.end_headers()


def main():
    ap = argparse.ArgumentParser(description="document workbench server")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8787)))
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()

    BOOK_TMP.mkdir(parents=True, exist_ok=True)
    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    url = f"http://{args.host}:{args.port}/"
    print(f"Document Workbench  →  {url}")
    print("Ctrl+C to stop.")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nbye")


if __name__ == "__main__":
    main()
