@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set "PYTHONPATH=%CD%"
set "PYTHONDONTWRITEBYTECODE=1"
set "GRADIO_ANALYTICS_ENABLED=False"
set "GRADIO_TEMP_DIR=%CD%\generated\gradio-cache"
set "SKIN_HOME=%CD%"
if exist "skin-root.local" set /p SKIN_HOME=<"skin-root.local"
if not defined SKIN_LORA_DIR set "SKIN_LORA_DIR=%SKIN_HOME%\checkpoints\sdxl_lora_pa_v2\final"
if not defined SKIN_PORT set "SKIN_PORT=7860"
set "PY_EXE=%SKIN_HOME%\.venv\Scripts\python.exe"
if not exist "%PY_EXE%" (
    echo Python environment missing. Run uv sync or set skin-root.local.
    if /i not "%~1"=="--check" pause
    exit /b 1
)
if /i "%~1"=="--check" (
    "%PY_EXE%" -c "from scripts.web_ui import app,LORA_DIR,GEPO_DIR,BLENDER,VARIANTS; print('Web UI OK, paired_v27:', 'paired_v27' in VARIANTS, 'pa_v2:', (LORA_DIR/'unet/adapter_model.safetensors').is_file(), 'Gepo:', (GEPO_DIR/'gepo.safetensors').is_file(), 'Blender:', BLENDER.is_file(), 'CLIP:', __import__('pathlib').Path('checkpoints/reviewer/clip.safetensors').is_file())"
    exit /b
)
if exist "skin-root.local" if not defined HF_HUB_OFFLINE set "HF_HUB_OFFLINE=1"
echo Skin Lab Studio 6.6 - http://127.0.0.1:%SKIN_PORT%
echo Stop with Ctrl+C. The model loads on first generation.
"%PY_EXE%" -m scripts.web_ui
if errorlevel 1 pause
endlocal
