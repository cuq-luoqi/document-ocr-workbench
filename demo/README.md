# 本地浏览器工作台

从项目根目录按 [README.md](../README.md) 和 [INSTALL.md](../INSTALL.md) 启动。前端在 `demo/static/`，HTTP 服务在 `demo/server.py`，文件夹批处理在 `demo/batch.py`，图片描述在 `demo/image_descriptions.py`。浏览器打开 <http://127.0.0.1:8787>。

## 工作流程

1. 单文件：上传 PDF 或图片，选择整页/区域，点击“开始解析”。左侧只做文件预览，右侧显示 Markdown/JSON。
2. 文件夹：输入服务所在电脑可访问的目录路径，选择模式，点击“开始 / 继续”。再次提交同路径、同模式即沿用断点。
3. 区域模式：先版面检测，再按区域 OCR、提取图片、定位表格单元格、组装 Markdown。描述阶段在 OCR 后独立执行。

单文件结果在 `demo/out/books/`；批处理结果在 `demo/out/batches/{批次号}/results/`，进度在同批次 `state.json`。Markdown 中保留图片 ID 和引用；描述只写到 `*_images.json` 的 `caption`。编号规则与断点条件见根目录 [README.md](../README.md)。

## 主要接口

| 接口 | 用途 |
| --- | --- |
| `GET /api/health` | 模型连接与区域依赖状态 |
| `GET /api/runtime` | 运行设备与进度 |
| `POST /api/book` | 提交 PDF |
| `POST /api/batch` | 提交文件夹与模式 |
| `GET /api/batch/{id}` | 批次状态 |
| `GET /api/descriptions/{id}` | 图片描述进度 |

服务与可识别文件夹须位于同一台机器。区域模式依赖 PaddleX PP-DocLayoutV3；整页模式无需版面模型。
