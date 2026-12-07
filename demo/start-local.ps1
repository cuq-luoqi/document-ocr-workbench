# Run the local Demo with Ollama OCR and CPU layout detection.
param([int]$Port = 8787)
$repo = Split-Path -Parent $PSScriptRoot
$env:XIAOMI_OCR_BACKEND = 'ollama'
$env:XIAOMI_OCR_MODEL = 'longwayxu/xiaomi-ocr-0:bf16'
$env:XIAOMI_OCR_LOCAL_URL = 'http://127.0.0.1:11434/v1'
$env:XIAOMI_OCR_LAYOUT_DEVICE = 'cpu'
$env:XIAOMI_OCR_LAYOUT_MODEL_DIR = Join-Path $repo '.runtime_cache\official_models\PP-DocLayoutV3'
$env:USERPROFILE = Join-Path $repo '.runtime_home'
$env:PADDLE_PDX_CACHE_HOME = Join-Path $repo '.runtime_cache'
$env:HF_HOME = Join-Path $repo '.runtime_cache'
$env:MPLCONFIGDIR = Join-Path $repo '.runtime_cache'
foreach ($path in @($env:USERPROFILE, $env:PADDLE_PDX_CACHE_HOME)) {
    New-Item -ItemType Directory -Path $path -Force | Out-Null
}
& (Join-Path $repo '.venv\Scripts\python.exe') (Join-Path $PSScriptRoot 'server.py') --port $Port
