"""Persistent folder OCR with image assets and resumable context descriptions."""
from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path
from postprocess.image_ids import document_id as make_document_id, valid_image_filename

SUPPORTED = {".pdf", ".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
_LOCK = threading.Lock()
_RUNNING: set[str] = set()


def _write_state(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    for attempt in range(20):
        try:
            temp.replace(path)
            return
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(0.02)


def _load_state(path: Path) -> dict:
    if not path.is_file():
        return {}
    for attempt in range(20):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(0.02)


def _summary(state: dict) -> dict:
    files = state.get("files", {})
    return {"id": state.get("id"), "folder": state.get("folder"),
            "output_dir": state.get("output_dir"), "status": state.get("status"),
            "mode": state.get("config", {}).get("mode", "page"),
            "total": len(files), "completed": sum(v["status"] == "done" for v in files.values()),
            "ocr_completed": sum(v["status"] in {"done", "ocr_done", "caption_error"} for v in files.values()),
            "failed": sum(v["status"] in {"error", "caption_error"} for v in files.values()),
            "images": sum(v.get("image_count", 0) for v in files.values()),
            "described": sum(v.get("caption_completed", 0) for v in files.values()),
            "current": state.get("current"), "phase": state.get("phase"),
            "errors": [{"file": name, "error": item.get("error", "")} for name, item in files.items()
                       if item["status"] in {"error", "caption_error"}][:20]}


def _page_cache_dir(output: Path, signature: str, config: dict) -> Path:
    key = hashlib.sha256(json.dumps({"source": str(output), "signature": signature,
                                     "config": config}, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    return output.with_name(output.name + ".pages") / key


def _cached_pages(directory: Path) -> dict[int, dict]:
    pages = {}
    if not directory.is_dir():
        return pages
    for path in directory.glob("*.json"):
        if not path.stem.isdecimal() or int(path.stem) < 1:
            continue
        try:
            row = json.loads(path.read_text(encoding="utf-8"))
            if (row.get("ok") is not True or not isinstance(row.get("text"), str)
                    or not isinstance(row.get("image_assets", []), list)
                    or any(not Path(asset["path"]).is_file() for asset in row.get("image_assets", []))):
                continue
            pages[int(path.stem)] = row
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return pages


def start(folder: str, output_root: Path, model_url: str, model: str, max_tokens: int,
          execute_tool, describe_images=None, *, mode: str = "region",
          caption_model: str = "", caption_version: str = "") -> dict:
    if mode not in {"page", "region"}:
        raise ValueError("识别模式只能是整页或区域")
    source = Path(folder).expanduser().resolve()
    if not source.is_dir():
        raise ValueError("文件夹不存在或无法读取")
    output_root = output_root.resolve()
    if source == output_root or output_root in source.parents:
        raise ValueError("不能把批处理输出目录作为输入目录")
    files = sorted((p for p in source.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED
                    and output_root not in p.resolve().parents), key=lambda p: str(p).lower())
    if not files:
        raise ValueError("文件夹中没有可识别的图片或 PDF")
    if len(files) > 10000:
        raise ValueError("单次最多处理 10000 个文件")
    job_key = str(source).casefold() + ("|page" if mode == "page" else "")
    job_id = hashlib.sha256(job_key.encode()).hexdigest()[:16]
    job_dir = output_root / job_id
    state_path = job_dir / "state.json"
    config = {"model": model, "model_url": model_url, "max_tokens": max_tokens,
              "mode": mode, "dpi": 150}
    caption_config = {"model": caption_model, "prompt_version": caption_version}
    with _LOCK:
        if job_id in _RUNNING:
            return _summary(_load_state(state_path))
        old = _load_state(state_path)
        previous = old.get("files", {}) if old.get("config") == config else {}
        entries = {}
        for path in files:
            rel = path.relative_to(source).as_posix()
            stat = path.stat()
            signature = f"{stat.st_size}:{stat.st_mtime_ns}"
            saved = previous.get(rel, {})
            output = job_dir / "results" / (rel + ".md")
            manifest = output.with_name(output.stem + "_images.json")
            reusable = (saved.get("status") in {"done", "ocr_done", "caption_error"}
                        and saved.get("signature") == signature and output.is_file()
                        and (mode == "page" or manifest.is_file()))
            if reusable and mode == "region":
                images = json.loads(manifest.read_text(encoding="utf-8")).get("images", [])
                assets_dir = output.with_name(output.stem + "_images")
                reusable = all((assets_dir / image["filename"]).is_file() for image in images)
            elif reusable:
                images = []
            if reusable:
                caption_current = (saved.get("status") == "done" and
                                   (not images or old.get("caption_config") == caption_config))
                entries[rel] = {**saved, "status": "done" if caption_current else "ocr_done",
                                "signature": signature, "output": str(output), "manifest": str(manifest),
                                "image_count": len(images), "error": ""}
            else:
                entries[rel] = {"status": "pending", "signature": signature, "error": "",
                                "output": str(output), "manifest": str(manifest),
                                "image_count": 0, "caption_completed": 0}
        state = {"id": job_id, "folder": str(source), "output_dir": str(job_dir),
                 "status": "running", "current": None, "phase": None,
                 "config": config, "caption_config": caption_config, "files": entries}
        _write_state(state_path, state)
        _RUNNING.add(job_id)
        threading.Thread(target=_run, args=(source, state_path, state, execute_tool, model_url, model, max_tokens,
                                            describe_images, mode),
                         daemon=True).start()
        return _summary(state)


def _run(source: Path, state_path: Path, state: dict, execute_tool, model_url: str,
         model: str, max_tokens: int, describe_images, mode: str) -> None:
    try:
        # Finish OCR for the folder before starting potentially long image captions.
        for rel, item in state["files"].items():
            if item["status"] != "pending":
                continue
            state["current"] = rel
            output = Path(item["output"])
            manifest = Path(item["manifest"])
            state["phase"] = "ocr"
            _write_state(state_path, state)
            source_path = source / Path(rel)
            is_pdf = source_path.suffix.lower() == ".pdf"
            try:
                args = {"model_url": model_url, "model": model, "max_tokens": max_tokens,
                        "mode": mode}
                if mode == "region":
                    doc_id = make_document_id(source_path.name, source_path.read_bytes())
                    assets_dir = output.with_name(output.stem + "_images")
                    try:
                        old_images = json.loads(manifest.read_text(encoding="utf-8")).get("images", [])
                    except (FileNotFoundError, ValueError):
                        old_images = []
                    args.update(assets_dir=str(assets_dir), asset_prefix=assets_dir.name,
                                document_id=doc_id, source_name=source_path.name)
                args.update({"pdf_path": str(source_path), "keep_partial": True,
                             "concurrency": 2 if mode == "region" else 4,
                             "dpi": 150} if is_pdf else {"image_path": str(source_path)})
                if is_pdf:
                    cache_dir = _page_cache_dir(output, item["signature"], state["config"])
                    args["cached_pages"] = _cached_pages(cache_dir)
                    failed_pages = []
                    def save_page(page, result):
                        if result.get("ok"):
                            _write_state(cache_dir / f"{page:04d}.json", result)
                        else:
                            failed_pages.append(f"{page}: {result.get('error', 'unknown error')}")
                    outcome = execute_tool("ocr_pdf", args, on_page=save_page)
                else:
                    outcome = execute_tool("ocr_image", args)
                if not outcome["ok"]:
                    raise RuntimeError(outcome["error"])
                result = outcome["result"]
                if is_pdf and result.get("failed_pages"):
                    raise RuntimeError(f"{result['failed_pages']} 页 OCR 失败；已保存成功页面断点。" +
                                       "；".join(failed_pages[:3]))
                output.parent.mkdir(parents=True, exist_ok=True)
                temp = output.with_suffix(".tmp")
                temp.write_text(result["markdown"], encoding="utf-8")
                temp.replace(output)
                if mode == "region":
                    _write_state(manifest, {"document_id": doc_id, "source_name": source_path.name,
                                            "source_path": str(source_path), "images": result.get("image_assets", [])})
                    current_filenames = {image["filename"] for image in result.get("image_assets", [])}
                    for image in old_images:
                        filename = image.get("filename", "")
                        if valid_image_filename(filename) and filename not in current_filenames:
                            (assets_dir / filename).unlink(missing_ok=True)
                item.update(status="ocr_done", image_count=len(result.get("image_assets", [])) if mode == "region" else 0,
                            caption_completed=0, error="")
            except Exception as exc:
                item.update(status="error", error=str(exc))
                _write_state(state_path, state)
                continue
            _write_state(state_path, state)
            if not item["image_count"]:
                item.update(status="done", caption_completed=0, error="")
                _write_state(state_path, state)
                continue
        for rel, item in state["files"].items():
            if item["status"] != "ocr_done":
                continue
            state["current"] = rel
            output = Path(item["output"])
            manifest = Path(item["manifest"])
            state["phase"] = "caption"
            _write_state(state_path, state)
            try:
                if describe_images is None:
                    raise RuntimeError("图片描述功能未配置")
                def progress(counts):
                    item.update(caption_completed=counts["completed"], caption_failed=counts["failed"])
                    _write_state(state_path, state)
                counts = describe_images(manifest, output, progress)
                item.update(caption_completed=counts["completed"], caption_failed=counts["failed"])
                if counts["failed"]:
                    raise RuntimeError(f"{counts['failed']} 张图片描述失败，可重新提交此文件夹继续")
                item.update(status="done", error="")
            except Exception as exc:
                item.update(status="caption_error", error=str(exc))
            _write_state(state_path, state)
        state["current"] = None
        state["phase"] = None
        state["status"] = "done" if all(v["status"] == "done" for v in state["files"].values()) else "partial"
        _write_state(state_path, state)
    finally:
        with _LOCK:
            _RUNNING.discard(state["id"])


def status(job_id: str, output_root: Path) -> dict | None:
    if not job_id or any(c not in "0123456789abcdef" for c in job_id):
        return None
    state = _load_state(output_root / job_id / "state.json")
    if not state:
        return None
    result = _summary(state)
    with _LOCK:
        if result["status"] == "running" and job_id not in _RUNNING:
            result["status"] = "interrupted"
    return result
