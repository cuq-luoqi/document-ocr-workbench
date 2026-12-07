"""Persistent local-folder OCR jobs for the browser demo."""
from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path

SUPPORTED = {".pdf", ".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
_LOCK = threading.Lock()
_RUNNING: set[str] = set()


def _write_state(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def _load_state(path: Path) -> dict:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _summary(state: dict) -> dict:
    files = state.get("files", {})
    return {"id": state.get("id"), "folder": state.get("folder"),
            "output_dir": state.get("output_dir"), "status": state.get("status"),
            "total": len(files), "completed": sum(v["status"] == "done" for v in files.values()),
            "failed": sum(v["status"] == "error" for v in files.values()),
            "current": state.get("current"),
            "errors": [{"file": name, "error": item.get("error", "")} for name, item in files.items()
                       if item["status"] == "error"][:20]}


def start(folder: str, output_root: Path, model_url: str, model: str, max_tokens: int,
          execute_tool) -> dict:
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
    job_id = hashlib.sha256(str(source).casefold().encode()).hexdigest()[:16]
    job_dir = output_root / job_id
    state_path = job_dir / "state.json"
    config = {"model": model, "model_url": model_url, "max_tokens": max_tokens}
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
            done = saved.get("status") == "done" and saved.get("signature") == signature and output.is_file()
            entries[rel] = {"status": "done" if done else "pending", "signature": signature,
                            "error": "", "output": str(output)}
        state = {"id": job_id, "folder": str(source), "output_dir": str(job_dir),
                 "status": "running", "current": None, "config": config, "files": entries}
        _write_state(state_path, state)
        _RUNNING.add(job_id)
        threading.Thread(target=_run, args=(source, state_path, state, execute_tool, model_url, model, max_tokens),
                         daemon=True).start()
        return _summary(state)


def _run(source: Path, state_path: Path, state: dict, execute_tool, model_url: str,
         model: str, max_tokens: int) -> None:
    try:
        for rel, item in state["files"].items():
            if item["status"] == "done":
                continue
            state["current"] = rel
            _write_state(state_path, state)
            source_path = source / Path(rel)
            is_pdf = source_path.suffix.lower() == ".pdf"
            args = {"model_url": model_url, "model": model, "max_tokens": max_tokens}
            args.update({"pdf_path": str(source_path), "mode": "page", "keep_partial": False,
                         "concurrency": 2} if is_pdf else {"image_path": str(source_path), "mode": "page"})
            try:
                outcome = execute_tool("ocr_pdf" if is_pdf else "ocr_image", args)
                if not outcome["ok"]:
                    raise RuntimeError(outcome["error"])
                output = Path(item["output"])
                output.parent.mkdir(parents=True, exist_ok=True)
                temp = output.with_suffix(".tmp")
                temp.write_text(outcome["result"]["markdown"], encoding="utf-8")
                temp.replace(output)
                item.update(status="done", error="")
            except Exception as exc:
                item.update(status="error", error=str(exc))
            _write_state(state_path, state)
        state["current"] = None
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
