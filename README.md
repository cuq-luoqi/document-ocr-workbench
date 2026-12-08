# 文档智能工作台

本项目是本地运行的 PDF 与图片识别工作台。浏览器负责上传、预览和查看结果；Python 服务负责 PDF 渲染、版面检测、OCR 调度、图片定位、Markdown 组装和结果保存。当前默认通过 Ollama 调用视觉语言模型 `longwayxu/xiaomi-ocr-0:bf16`。模型名称是外部模型的真实标识，不代表本项目的品牌。

## 能做什么

- **整页识别**：将每页渲染为图像，交给模型一次性生成 Markdown。适合排版简单或需要保留整页语义的文档。
- **区域识别**：用 PP-DocLayoutV3 找到文字、表格、公式、图片等区域，分别识别并按页面坐标组装 Markdown。对多栏及复杂版面更可控。
- **图片定位**：区域模式保存检测到的图片，生成可追溯的图片 ID；可靠匹配表格网格时，将图片引用插入相应单元格。
- **图片描述**：OCR 保存后，按页总结上下文，再把局部图片与位置、同行文字交给 Ollama。描述写入图片清单的 `caption`，不写进 Markdown。
- **文件夹识别**：递归识别 PDF 和常见图片；整页与区域分别保存断点，重跑时跳过已完成且未变化的文件。
- **其他任务**：字段提取、图像问答、PDF 内嵌图片提取、结果预览与下载、运行状态查看。

扫描件可以处理：PDF 页面先渲染成图像再识别。单独的“图片提取”任务读取 PDF 内嵌位图；扫描件中的图例/插图请使用区域识别。

## 本地启动（Windows + Ollama）

无 sudo 的 Linux GPU 服务器部署见 [DEPLOY_LINUX.md](DEPLOY_LINUX.md)。

需要 Python 3.10+、已安装并运行的 Ollama。先在项目根目录执行：

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
ollama pull longwayxu/xiaomi-ocr-0:bf16
.\demo\start-local.ps1
```

打开 <http://127.0.0.1:8787>。如果 PowerShell 禁止脚本执行，可在当前终端使用 `Set-ExecutionPolicy -Scope Process Bypass` 后重试。启动脚本设置 `DOC_OCR_BACKEND=ollama`、模型名和本机地址，然后启动 `demo/server.py`。模型推理由 Ollama 负责；GPU 使用情况取决于 Ollama 和设备。查看 `ollama ps` 或页面“运行详情”。

只用整页模式时，以上依赖足够。区域模式还需安装与系统/CUDA 兼容的 PaddlePaddle，然后：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-paddlex.txt
```

首次区域识别会加载或下载 PP-DocLayoutV3。启动脚本默认使用 CPU 做版面检测；如果已配置 Paddle GPU 环境，可修改 `DOC_OCR_LAYOUT_DEVICE`。更多运行环境细节见 [INSTALL.md](INSTALL.md)、[OLLAMA.md](OLLAMA.md)。

也可使用 vLLM/SGLang 提供 OpenAI 兼容接口：设置 `DOC_OCR_BACKEND=openai`、`DOC_OCR_LOCAL_URL` 和 `DOC_OCR_MODEL` 后运行 `python demo/server.py --port 8787`。服务只接受本机回环地址。

## 使用与输出

浏览器上传单个 PDF/图片，选择“整页”或“区域”，点击“开始解析”。“文件夹识别”输入**运行服务的这台电脑**上的绝对路径，并选择独立的批处理模式。

| 路径 | 内容 |
| --- | --- |
| `demo/out/books/` | 单文件 PDF 任务的 Markdown、图片 JSON 与图片目录 |
| `demo/out/batches/{批次号}/results/` | 批处理结果，保留输入文件夹的相对目录 |
| `demo/out/batches/{批次号}/state.json` | 每个文件的 OCR 与图片描述进度 |

批处理结果示例：`results/子目录/文档.pdf.md`、`results/子目录/文档.pdf_images.json`、`results/子目录/文档.pdf_images/{图片ID}.png`。图片清单只在区域模式产生。再次提交同一文件夹与同一模式，会沿用断点；更换模型或输出长度会重新 OCR，调整描述模型或提示词版本只重做描述。已完成 OCR 而描述失败的文件，可只补做描述。PDF 的成功页面另外保存在同名 `.pages/` 断点目录；中断后只重识别缺失页面。批处理会先完成所有待处理文件的 OCR，再集中生成图片描述。

区域 OCR 的某个裁剪块达到输出上限时会将 Token 预算逐次加倍，最多到 16384。图片描述的页摘要若返回无效 JSON，会缩短输入重试；仍失败时直接截取该页 OCR 原文作为上下文，并在 `page_summaries` 标注 `ocr_text_fallback`。这类恢复不会丢弃已保存的 Markdown 和图片。

### 图片 ID 与页码

```text
文档 ID = D-{文件名主干}-{原始文件 SHA-256 前 12 位}
图片 ID = {文档 ID}-P{物理页码至少 4 位}-I{页内序号至少 3 位}
图片文件名 = {图片 ID}.png
```

例如 `D-滚动轴承-3f667f44bc8f-P0003-I002.png` 表示该内容版本的第 3 个 PDF 物理页、第 2 张检测图片。页码从 1 开始，包含封面；单张图片输入为 `P0001`。图片顺序按检测框从上到下、同一高度从左到右。文件名主干做 Unicode NFC 规范化，不安全字符改为下划线，最多 32 字；原始文件名与检测坐标保留在 JSON 中。检测模型或阈值变化可能改变页内序号，长期引用请保留 JSON 坐标。运行任务号仅用于输出目录，不属于图片 ID。

表格图片匹配依赖可识别的网格与 OCR HTML 行列一致。匹配成功时，Markdown 单元格中写入图片引用，清单包含 `table_row`、`table_column`、`row_text` 和 `placement_source`；无法可靠匹配时保留图片及其坐标，不猜测位置。

图片描述清单的 `caption` 包含上下文、可见内容、描述、依据和状态；模型无法确认的细节会标记 `needs_review`。后台每页总结一次，随后逐张处理，OCR 结果可先查看。重启后可调用 `POST /api/descriptions/{任务号}/start` 继续，或运行：

```powershell
.\.venv\Scripts\python.exe demo\image_descriptions.py --all demo\out\books
```

## 代码入口

| 位置 | 职责 |
| --- | --- |
| `demo/static/index.html`、`app.js`、`style.css` | 界面结构、交互和样式 |
| `demo/server.py` | HTTP API、单文件任务与结果保存 |
| `demo/batch.py` | 文件夹遍历、断点和批处理输出 |
| `demo/image_descriptions.py` | 图片上下文总结与描述 |
| `skills/document-ocr/mcp_ocr_server.py` | 共用 OCR/版面流水线与 MCP 服务 |
| `postprocess/` | Markdown 组装、图片 ID、表格图片定位 |
| `evaluation_pipeline/` | 独立的评测与推理脚本 |

常用 API：`GET /api/health`、`GET /api/runtime`、`POST /api/book`（PDF 任务）、`POST /api/batch`、`GET /api/batch/{批次号}`、`GET /api/descriptions/{任务号}`。前端请求格式可参考 `demo/static/app.js`。

## 验证

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p 'test_*.py' -v
node --test tests\test_preview.cjs
node --check demo\static\app.js
.\.venv\Scripts\python.exe skills\document-ocr\scripts\selftest.py
```

## 来源与许可

项目代码基于原有开源仓库演进，保留原许可和第三方声明：[LICENSE](LICENSE)、[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。当前默认模型及其权重来自独立提供方；使用模型时请另行遵守模型自身许可。原始模型标识 `SeerRay-Lab/Xiaomi-OCR-0` 和 Ollama 包标识 `longwayxu/xiaomi-ocr-0:bf16` 保留用于正确配置与溯源。
