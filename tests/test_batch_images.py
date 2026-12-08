"""Batch OCR must save images and resume captions without repeating OCR."""
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "demo"))
import batch


class BatchImagesTest(unittest.TestCase):
    def test_pdf_page_checkpoint_survives_failed_file_and_resume(self):
        scratch = Path(__file__).resolve().parents[1] / "demo" / "out"
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as directory:
            root = Path(directory)
            source = root / "input"
            source.mkdir()
            (source / "book.pdf").write_bytes(b"%PDF-1.7 example")
            output_root = root / "batches"
            calls = []

            def execute_tool(name, args, on_page=None):
                calls.append(set(args.get("cached_pages", {})))
                if len(calls) == 1:
                    on_page(1, {"ok": True, "text": "保存的第一页", "usage": {},
                                "ms": 1, "error": "", "image_assets": []})
                    on_page(2, {"ok": False, "text": "", "usage": {}, "ms": 1,
                                "error": "second page failed"})
                    return {"ok": True, "result": {"failed_pages": 1, "markdown": "partial"}}
                return {"ok": True, "result": {"markdown": "保存的第一页\n\n第二页", "image_assets": []}}

            def run():
                started = batch.start(str(source), output_root, "http://localhost/v1",
                                      "model", 4096, execute_tool, mode="page")
                for _ in range(100):
                    result = batch.status(started["id"], output_root)
                    if result["status"] != "running":
                        return result
                    time.sleep(0.02)
                self.fail("batch did not finish")

            self.assertEqual(run()["failed"], 1)
            self.assertEqual(run()["completed"], 1)
            self.assertEqual(calls, [set(), {1}])

    def test_folder_finishes_ocr_before_caption_phase(self):
        scratch = Path(__file__).resolve().parents[1] / "demo" / "out"
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as directory:
            root = Path(directory)
            source = root / "input"
            source.mkdir()
            for name in ("a.png", "b.png"):
                (source / name).write_bytes(name.encode())
            events = []

            def execute_tool(name, args):
                events.append("ocr:" + args["source_name"])
                assets_dir = Path(args["assets_dir"])
                assets_dir.mkdir(parents=True, exist_ok=True)
                image_id = args["document_id"] + "-P0001-I001"
                picture = assets_dir / (image_id + ".png")
                picture.write_bytes(b"crop")
                return {"ok": True, "result": {"markdown": "识别文字", "image_assets": [
                    {"image_id": image_id, "page": 1, "filename": picture.name, "path": str(picture)}]}}

            def describe(manifest, markdown, progress):
                events.append("caption:" + manifest.name)
                progress({"completed": 1, "failed": 0})
                return {"completed": 1, "failed": 0}

            started = batch.start(str(source), root / "batches", "http://localhost/v1",
                                  "model", 4096, execute_tool, describe, mode="region")
            for _ in range(100):
                result = batch.status(started["id"], root / "batches")
                if result["status"] != "running":
                    break
                time.sleep(0.02)
            self.assertEqual(result["status"], "done")
            self.assertEqual(events[:2], ["ocr:a.png", "ocr:b.png"])
            self.assertEqual(len(events), 4)

    def test_page_and_region_modes_keep_separate_checkpoints(self):
        scratch = Path(__file__).resolve().parents[1] / "demo" / "out"
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as directory:
            root = Path(directory)
            source = root / "input"
            source.mkdir()
            (source / "page.png").write_bytes(b"sample")
            calls = []
            def execute_tool(name, args):
                calls.append(args)
                return {"ok": True, "result": {"markdown": args["mode"] + " text", "image_assets": []}}
            def run(mode):
                started = batch.start(str(source), root / "batches", "http://local/v1",
                                      "ocr-model", 4096, execute_tool, mode=mode)
                for _ in range(100):
                    result = batch.status(started["id"], root / "batches")
                    if result["status"] != "running":
                        return result
                    time.sleep(0.02)
                self.fail("batch did not finish")
            region = run("region")
            page = run("page")
            self.assertNotEqual(region["id"], page["id"])
            self.assertEqual((region["mode"], page["mode"]), ("region", "page"))
            self.assertEqual((Path(region["output_dir"]) / "results" / "page.png.md").read_text(), "region text")
            self.assertEqual((Path(page["output_dir"]) / "results" / "page.png.md").read_text(), "page text")
            self.assertTrue((Path(region["output_dir"]) / "results" / "page.png_images.json").is_file())
            self.assertFalse((Path(page["output_dir"]) / "results" / "page.png_images.json").exists())
            self.assertEqual(len(calls), 2)
            self.assertNotIn("assets_dir", calls[1])
            run("page")
            run("region")
            self.assertEqual(len(calls), 2)

    def test_caption_retry_keeps_ocr_result_and_markdown(self):
        scratch = Path(__file__).resolve().parents[1] / "demo" / "out"
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as directory:
            root = Path(directory)
            source = root / "input"
            source.mkdir()
            (source / "figure.png").write_bytes(b"example input")
            output_root = root / "batches"
            ocr_calls = []
            caption_calls = []

            def execute_tool(name, args):
                ocr_calls.append((name, args))
                self.assertEqual(args["mode"], "region")
                self.assertEqual(args["source_name"], "figure.png")
                image_id = args["document_id"] + "-P0001-I001"
                assets_dir = Path(args["assets_dir"])
                assets_dir.mkdir(parents=True, exist_ok=True)
                (assets_dir / (image_id + ".png")).write_bytes(b"crop")
                return {"ok": True, "result": {
                    "markdown": "原文 ![图片](figure.png_images/" + image_id + ".png)",
                    "image_assets": [{"image_id": image_id, "page": 1,
                                      "filename": image_id + ".png"}]}}

            def describe(manifest_path, markdown_path, progress):
                caption_calls.append(manifest_path)
                if len(caption_calls) == 1:
                    raise RuntimeError("temporary model failure")
                saved = json.loads(manifest_path.read_text(encoding="utf-8"))
                saved["images"][0]["caption"] = {"description": "对应原文中的图片。", "status": "complete"}
                manifest_path.write_text(json.dumps(saved, ensure_ascii=False), encoding="utf-8")
                progress({"completed": 1, "failed": 0})
                return {"completed": 1, "failed": 0}

            def run(caption_model="model-a"):
                started = batch.start(str(source), output_root, "http://localhost:11434/v1",
                                      "ocr-model", 4096, execute_tool, describe,
                                      caption_model=caption_model, caption_version="v1")
                for _ in range(100):
                    result = batch.status(started["id"], output_root)
                    if result["status"] != "running":
                        return result
                    time.sleep(0.02)
                self.fail("batch did not finish")

            first = run()
            self.assertEqual((first["status"], first["ocr_completed"], first["failed"]),
                             ("partial", 1, 1))
            second = run()
            self.assertEqual((second["status"], second["completed"], second["described"]),
                             ("done", 1, 1))
            self.assertEqual(len(ocr_calls), 1)
            self.assertEqual(len(caption_calls), 2)
            result_dir = Path(second["output_dir"]) / "results"
            markdown = result_dir / "figure.png.md"
            manifest = result_dir / "figure.png_images.json"
            self.assertIn("figure.png_images/", markdown.read_text(encoding="utf-8"))
            self.assertNotIn("对应原文中的图片", markdown.read_text(encoding="utf-8"))
            self.assertEqual(json.loads(manifest.read_text(encoding="utf-8"))["images"][0]
                             ["caption"]["description"], "对应原文中的图片。")
            run()
            self.assertEqual((len(ocr_calls), len(caption_calls)), (1, 2))
            run(caption_model="model-b")
            self.assertEqual((len(ocr_calls), len(caption_calls)), (1, 3))
            previous_filename = json.loads(manifest.read_text(encoding="utf-8"))["images"][0]["filename"]
            (source / "figure.png").write_bytes(b"changed example input")
            run(caption_model="model-b")
            self.assertEqual((len(ocr_calls), len(caption_calls)), (2, 4))
            self.assertFalse((result_dir / "figure.png_images" / previous_filename).exists())


if __name__ == "__main__":
    unittest.main()
