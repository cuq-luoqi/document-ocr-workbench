"""Region OCR should recover when one crop exceeds the default output budget."""
import base64
import importlib.util
import io
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "skills" / "document-ocr"))
spec = importlib.util.spec_from_file_location("document_ocr_region_test", ROOT / "skills" / "document-ocr" / "mcp_ocr_server.py")
pipeline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pipeline)


class RegionRetryTest(unittest.TestCase):
    def test_pdf_uses_saved_pages_without_repeating_ocr(self):
        saved = {1: {"ok": True, "text": "第一页已保存", "usage": {}, "ms": 1,
                     "error": "", "image_assets": []}}
        completed = []
        with patch.object(pipeline, "_read_bytes", return_value=b"%PDF"), \
             patch.object(pipeline, "_render_pdf", return_value=[b"first", b"second"]), \
             patch.object(pipeline, "ocr_image", return_value={"markdown": "第二页新识别", "usage": {},
                                                               "image_assets": []}) as ocr:
            result = pipeline.ocr_pdf(pdf_path="unused.pdf", cached_pages=saved,
                                      on_page=lambda page, row: completed.append(page))
        self.assertEqual(ocr.call_count, 1)
        self.assertEqual(completed, [2])
        self.assertIn("第一页已保存", result["markdown"])
        self.assertIn("第二页新识别", result["markdown"])

    def test_pdf_keeps_other_pages_when_one_page_fails(self):
        completed = []
        with patch.object(pipeline, "_read_bytes", return_value=b"%PDF"), \
             patch.object(pipeline, "_render_pdf", return_value=[b"first", b"second"]), \
             patch.object(pipeline, "ocr_image", side_effect=[RuntimeError("bad page"),
                 {"markdown": "可用页面", "usage": {}, "image_assets": []}]):
            result = pipeline.ocr_pdf(pdf_path="unused.pdf", keep_partial=True,
                                      concurrency=1, on_page=lambda page, row: completed.append((page, row["ok"])))
        self.assertEqual(result["failed_pages"], 1)
        self.assertIn((2, True), completed)
        self.assertIn("可用页面", result["markdown"])

    def test_retries_truncated_crop_with_larger_budget(self):
        buffer = io.BytesIO()
        Image.new("RGB", (64, 64), "white").save(buffer, format="PNG")
        region = {"bbox_2d": [0, 0, 64, 64], "label": "text", "task_type": "text"}
        with patch.object(pipeline, "_layout_regions", return_value=[region]), \
             patch.object(pipeline, "_chat", side_effect=[
                 RuntimeError("Model output was truncated (max_tokens=4096)"),
                 {"text": "识别成功", "usage": {}}]) as chat:
            result = pipeline.ocr_image(image_base64=base64.b64encode(buffer.getvalue()).decode(),
                                        mode="region", max_tokens=4096)
        self.assertEqual([call.args[2] for call in chat.call_args_list], [4096, 8192])
        self.assertIn("识别成功", result["markdown"])


if __name__ == "__main__":
    unittest.main()
