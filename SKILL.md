---
name: document-ocr-setup
description: Configure this repository's local document OCR workbench and optional MCP service.
---

# 文档 OCR 工作台

先阅读 [README.md](README.md) 与 [INSTALL.md](INSTALL.md)。项目的本地网页入口是 `demo/server.py`；共用 OCR 与版面流水线位于 `skills/document-ocr/mcp_ocr_server.py`。如需在 Codex 中注册 MCP，使用 `skills/document-ocr/install.sh --agent=codex`。实际模型名由 `DOC_OCR_MODEL` 配置。
