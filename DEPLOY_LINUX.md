# Linux 服务器部署（无 sudo）

本说明适用于 Ubuntu 22.04、NVIDIA RTX A6000、无 sudo 权限的环境。项目代码与模型都放在当前用户目录，网页只监听 `127.0.0.1:8787`，通过 SSH 端口转发访问。初次部署从头处理服务器上的输入文件夹；Windows 批处理断点不随代码迁移。

## 1. 上传代码

将项目源码（不含 `.venv/`、`demo/out/` 和 `.runtime_cache/`）放到 `~/llm/document-ocr-workbench/`。如果使用本地生成的 `document-ocr-workbench-src.tar.gz`：

```bash
mkdir -p ~/llm/document-ocr-workbench
tar -xzf ~/llm/document-ocr-workbench-src.tar.gz -C ~/llm/document-ocr-workbench
cd ~/llm/document-ocr-workbench
```

待识别 PDF/图片也必须上传到服务器上的目录；浏览器的“文件夹识别”输入该目录的**服务器绝对路径**。

## 2. 无 sudo 安装 Ollama

服务器从 Ollama 官网下载压缩包较慢，因此使用 conda-forge 的完整 CUDA 12.9 包。该包包含 `llama-server` 与 GPU 动态库，不需要 sudo：

```bash
mkdir -p "$HOME/.local/ollama" "$HOME/llm/ollama-models"
curl -fLsS -C - https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge/linux-64/ollama-0.40.18-cuda_129h63bc95c_0.conda -o "$HOME/llm/ollama-cuda129-full.conda"
unzip -p "$HOME/llm/ollama-cuda129-full.conda" 'pkg-*.tar.zst' | zstd -dc | tar -xf - -C "$HOME/.local/ollama"
"$HOME/.local/ollama/bin/ollama" --version
```

在独立 tmux 会话中启动 Ollama，限定使用当前较空闲的物理 GPU 1：

```bash
tmux new -d -s doc-ollama "LD_LIBRARY_PATH=$HOME/miniconda3/lib CUDA_VISIBLE_DEVICES=1 OLLAMA_HOST=127.0.0.1:11434 OLLAMA_MODELS=$HOME/llm/ollama-models $HOME/.local/ollama/bin/ollama serve"
OLLAMA_HOST=http://127.0.0.1:11434 OLLAMA_MODELS="$HOME/llm/ollama-models" "$HOME/.local/ollama/bin/ollama" pull longwayxu/xiaomi-ocr-0:bf16
"$HOME/.local/ollama/bin/ollama" ps
```

`LD_LIBRARY_PATH` 指向现有 Conda 的新版 `libstdc++`，否则服务器 Ubuntu 22.04 的系统库缺少 `CXXABI_1.3.15`。`CUDA_VISIBLE_DEVICES` 的数字索引可能随硬件枚举变化，长期运行可以用 `nvidia-smi -L` 给出的 GPU UUID 固定。Ollama 官方[硬件说明](https://docs.ollama.com/gpu)列出 RTX A6000 支持，并说明了多卡选择方式。

## 3. Python 与区域检测

使用现有 Conda 创建项目内的独立环境；无需修改 base 环境：

```bash
cd ~/llm/document-ocr-workbench
~/miniconda3/bin/conda create -p "$PWD/.venv" python=3.11 pip -y
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install paddlepaddle-gpu==3.3.0 -i https://www.paddlepaddle.org.cn/packages/stable/cu130/
.venv/bin/python -m pip install -r requirements-paddlex.txt
.venv/bin/python -c 'import paddle; print(paddle.__version__, paddle.is_compiled_with_cuda()); paddle.utils.run_check()'
```

Paddle 的 [Linux pip 安装说明](https://github.com/PaddlePaddle/docs/blob/develop/docs/install/pip/linux-pip_en.md)列出 Python 3.9–3.13 与 CUDA 13.0 软件源；`nvidia-smi` 中的驱动为 580.105.08。区域模式使用 PP-DocLayoutV3；首次运行会下载权重。整页模式可以先跳过 Paddle 安装。

## 4. 启动与访问

先验证前端与模型连接，并让 Paddle 版面模型使用另一张物理 GPU 2。设置 `CUDA_VISIBLE_DEVICES=2` 后，进程内的 `gpu:0` 对应物理 GPU 2：

```bash
cd ~/llm/document-ocr-workbench
CUDA_VISIBLE_DEVICES=2 DOC_OCR_LAYOUT_DEVICE=gpu:0 bash demo/start-local.sh
```

在服务器上检查 `curl http://127.0.0.1:8787/api/health` 与 `nvidia-smi`。确认可用后可放到 tmux 会话中长期运行：

```bash
tmux new -d -s doc-ocr 'cd ~/llm/document-ocr-workbench && CUDA_VISIBLE_DEVICES=2 DOC_OCR_LAYOUT_DEVICE=gpu:0 bash demo/start-local.sh'
tmux capture-pane -pt doc-ocr | tail -30
```

在本机建立 SSH 隧道：

```powershell
ssh -N -L 8787:127.0.0.1:8787 luoq
```

然后在本机浏览器打开 <http://127.0.0.1:8787>。端口只在服务器本机监听，避免无认证的工作台直接暴露在网络上。批处理结果保存在服务器的 `~/llm/document-ocr-workbench/demo/out/batches/`。

## 5. 检查与停止

```bash
.venv/bin/python -m unittest discover -s tests -p 'test_*.py'
.venv/bin/python skills/document-ocr/scripts/selftest.py
tmux ls
```

停止时分别在 `tmux attach -t doc-ocr` 或 `tmux attach -t doc-ollama` 中按 `Ctrl+C`。再次提交同一服务器文件夹和相同模式时，批处理沿用该服务器上的断点。
