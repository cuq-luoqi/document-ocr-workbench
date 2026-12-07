# 安装与运行

项目整体说明见 [README.md](README.md)。

## Python 环境

在项目根目录安装 Python 3.10+ 环境：

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

整页 OCR 不需要 PaddleX。区域模式先按运行平台和 CUDA 版本安装兼容的 PaddlePaddle，再安装 `requirements-paddlex.txt`。PP-DocLayoutV3 的权重首次使用时下载，也可用 `DOC_OCR_LAYOUT_MODEL_DIR` 指向已有权重，并用 `DOC_OCR_LAYOUT_DEVICE` 指定设备。

## 推理服务

推荐本地 Ollama：

```powershell
ollama pull longwayxu/xiaomi-ocr-0:bf16
.\demo\start-local.ps1
```

启动脚本配置本机 Ollama 地址 `http://127.0.0.1:11434/v1`、模型名及 CPU 版面检测。也可以自行设置下列环境变量并启动 `python demo/server.py --port 8787`：

| 变量 | 含义 |
| --- | --- |
| `DOC_OCR_BACKEND` | `ollama` 或 `openai`（vLLM/SGLang） |
| `DOC_OCR_LOCAL_URL` | 本机 OpenAI 兼容接口，包含 `/v1` |
| `DOC_OCR_MODEL` | 服务实际返回的模型 ID |
| `DOC_OCR_LAYOUT_DEVICE` | 版面模型设备，如 `cpu` |
| `DOC_OCR_LAYOUT_MODEL_DIR` | 可选的本地版面权重目录 |
| `DOC_OCR_MAX_TOKENS` | MCP 默认最大输出长度 |
| `DOC_OCR_CONCURRENCY` | 并发推理请求数 |
| `DOC_OCR_CAPTION_MODEL` | 可选的 Ollama 图片描述模型 |
| `DOC_OCR_CAPTION_URL` | 图片描述使用的 Ollama 地址 |

模型连接状态由 `GET /api/health` 报告；区域模式还需确认布局依赖和权重加载。提示输出截断时，在页面设置中调整最大输出 Token；模型上下文同时容纳图像、提示词与输出。

## MCP

可选的 MCP 服务位于 `skills/document-ocr/`。在 Bash 环境中运行 `bash skills/document-ocr/install.sh --agent=codex` 可创建该服务的独立虚拟环境和客户端配置。其模型地址与后端使用上表环境变量；详情见 [技能说明](skills/document-ocr/SKILL.md)。
