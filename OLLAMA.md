# Ollama 模型配置

本项目默认通过 Ollama 调用视觉模型 `longwayxu/xiaomi-ocr-0:bf16`。请先安装、启动 Ollama，并执行：

```powershell
ollama pull longwayxu/xiaomi-ocr-0:bf16
.\demo\start-local.ps1
```

浏览器地址为 <http://127.0.0.1:8787>。启动脚本设置 `DOC_OCR_BACKEND=ollama`、`DOC_OCR_MODEL=longwayxu/xiaomi-ocr-0:bf16` 和 `DOC_OCR_LOCAL_URL=http://127.0.0.1:11434/v1`。使用其他已安装模型时，将 `DOC_OCR_MODEL` 改为其准确标签。图片描述另可通过 `DOC_OCR_CAPTION_MODEL` 选模型。

`ollama ps` 可查看模型是否加载及 GPU/CPU 分配。整页模式只需基础 Python 依赖；区域模式还需要 PaddlePaddle、PaddleX 和 PP-DocLayoutV3，安装方法见 [INSTALL.md](INSTALL.md)。不同后端的输出可能不同，尤其是公式与复杂表格，建议用自己的文档验证。
