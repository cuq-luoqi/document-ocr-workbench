"""The post-OCR caption phase must resume without repeating model calls."""
import json
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "demo"))
import image_descriptions


class CaptionResumeTest(unittest.TestCase):
    def test_invalid_page_summary_retries_then_uses_ocr_text(self):
        malformed = json.JSONDecodeError("Unterminated string", '{"summary":"abc', 11)
        with patch.object(image_descriptions, "_ollama_chat", side_effect=[malformed, malformed]) as chat:
            result, timing = image_descriptions._request_page_summary("本页介绍齿轮参数。", "model", "http://local")
        self.assertEqual(chat.call_count, 2)
        self.assertEqual(result["status"], "ocr_text_fallback")
        self.assertEqual(result["summary"], "本页介绍齿轮参数。")
        self.assertEqual(timing, {})

    def test_json_only_and_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            picture = root / "figure.png"
            Image.new("RGB", (80, 60), "white").save(picture)
            identifier = "D-example-0123456789ab-P0001-I001"
            manifest = root / "job_images.json"
            markdown = root / "job.md"
            manifest.write_text(json.dumps({"images": [{"image_id": identifier, "page": 1,
                                                          "path": str(picture), "row_text": "面积 A",
                                                          "description": "表格内图例"}]}), encoding="utf-8")
            markdown.write_text("<!-- page 1 -->\n\n表格文字\n\n---\n\n<!-- page 2 -->\n\n第二页", encoding="utf-8")
            original_markdown = markdown.read_text(encoding="utf-8")

            def describe(item, context, model, url, image_bytes):
                self.assertTrue(image_bytes)
                self.assertEqual(context["page_summary"], "本页介绍表格文字。")
                return ({"image_id": item["image_id"], "visual_content": "图例",
                         "context": "面积 A", "description": "这是与面积 A 对应的图例。",
                         "evidence": ["面积 A"], "status": "complete"}, {"total_ms": 1})

            with patch.object(image_descriptions, "_request_page_summary",
                              return_value=({"topic": "表格", "summary": "本页介绍表格文字。"}, {})) as summarize, \
                 patch.object(image_descriptions, "_request_description", side_effect=describe) as call:
                first = image_descriptions.describe_manifest(manifest, markdown)
                second = image_descriptions.describe_manifest(manifest, markdown)
                Image.new("RGB", (80, 60), "black").save(picture)
                third = image_descriptions.describe_manifest(manifest, markdown)
            self.assertEqual(summarize.call_count, 1)
            self.assertEqual(call.call_count, 2)
            self.assertEqual((first["completed"], second["cached"]), (1, 1))
            self.assertEqual((first["summaries"], second["summaries_cached"]), (1, 1))
            self.assertEqual((third["summaries_cached"], third["cached"]), (1, 0))
            self.assertEqual(markdown.read_text(encoding="utf-8"), original_markdown)
            self.assertEqual(json.loads(manifest.read_text(encoding="utf-8"))["images"][0]["caption"]["status"], "complete")

    def test_removes_legacy_markdown_section(self):
        source = "原文\n\n<!-- image-descriptions:1:start -->\n## 图片描述\n旧描述\n<!-- image-descriptions:1:end -->\n"
        self.assertEqual(image_descriptions._strip_legacy_description_sections(source), "原文\n")

    def test_visual_request_and_unsupported_depth_review(self):
        item = {"image_id": "D-example-0123456789ab-P0001-I001"}
        context = {"page": 1, "page_summary": "本页介绍截面参数。", "table_row": 2,
                   "table_column": 1, "column_header": "截面形状", "table_title": "常用截面",
                   "same_row_column_names": ["面积", "惯性矩"]}
        def reply(payload, url, parse_json=True):
            self.assertFalse(parse_json)
            self.assertEqual(len(payload["messages"][1]["images"]), 1)
            self.assertIn("本页介绍截面参数", payload["messages"][1]["content"])
            return "图中是圆柱体，内部有斜线填充，周围有标注线。", {}
        picture = io.BytesIO()
        Image.new("RGB", (10, 10), "white").save(picture, format="PNG")
        with patch.object(image_descriptions, "_ollama_chat", side_effect=reply):
            result, _ = image_descriptions._request_description(item, context, "model", "http://local",
                                                                  picture.getvalue())
        self.assertEqual(result["status"], "needs_review")
        self.assertNotIn("圆柱体", result["description"])
        self.assertIn("圆柱体", result["raw_visual_content"])


if __name__ == "__main__":
    unittest.main()
