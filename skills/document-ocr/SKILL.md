---
name: document-ocr
description: Use the local document OCR MCP service for images, PDFs, fields, and visual questions.
---

# 本地文档 OCR

此 MCP 服务调用本机视觉模型，提供 `ocr_image`、`ocr_pdf`、`kie_image`、`vqa_image` 和 `runtime_status`。服务入口为 `mcp_ocr_server.py`，与网页端共用解析和后处理代码。

在完整项目目录中，先配置并启动本地推理服务。默认 OpenAI 兼容地址为 `http://127.0.0.1:8000/v1`，默认模型 ID 为 `SeerRay-Lab/Xiaomi-OCR-0`；Ollama 可配置为 `DOC_OCR_BACKEND=ollama`、`DOC_OCR_LOCAL_URL=http://127.0.0.1:11434/v1`、`DOC_OCR_MODEL=longwayxu/xiaomi-ocr-0:bf16`。

运行 `bash skills/document-ocr/install.sh --agent=codex` 创建 MCP 虚拟环境、写入配置并注册 Codex。其他客户端可以使用生成的 `mcp-config.json`。区域解析需另外安装 PaddlePaddle、PaddleX 和 PP-DocLayoutV3；参见项目 [安装说明](../../INSTALL.md)。
