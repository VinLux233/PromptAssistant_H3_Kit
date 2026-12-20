@echo off
setlocal enabledelayedexpansion

REM ============================================================================
REM PromptAssistant_H3_Kit - Windows Offline Installer (MIT)
REM Installs custom_nodes/director_json_parser and 4 atomic workflows into an
REM existing ComfyUI directory without touching torch/cuda/numpy dependencies.
REM
REM Usage:
REM   install_deps.bat <COMFYUI_ROOT> [--dry-run] [--link]
REM ============================================================================

set "SCRIPT_DIR=%~dp0"
set "COMFYUI_ROOT="
set "DRY_RUN=0"
set "USE_LINK=0"

:parse_args
if "%~1"=="" goto after_parse
if /I "%~1"=="--dry-run" (
    set "DRY_RUN=1"
    shift
    goto parse_args
)
if /I "%~1"=="--link" (
    set "USE_LINK=1"
    shift
    goto parse_args
)
if /I "%~1"=="-h" goto show_usage
if /I "%~1"=="--help" goto show_usage
if not defined COMFYUI_ROOT (
    set "COMFYUI_ROOT=%~1"
    shift
    goto parse_args
)
echo [ERROR] Unknown argument: %~1
goto show_usage

:after_parse
if not defined COMFYUI_ROOT (
    echo [ERROR] Missing required ^<COMFYUI_ROOT^> argument.
    goto show_usage
)

if not exist "%COMFYUI_ROOT%" (
    echo [ERROR] ComfyUI directory does not exist: "%COMFYUI_ROOT%"
    exit /b 1
)

for %%I in ("%SCRIPT_DIR%..") do set "KIT_ROOT=%%~fI"
set "SRC_PLUGIN=%KIT_ROOT%\custom_nodes\director_json_parser"
set "SRC_WORKFLOWS=%KIT_ROOT%\workflows"
set "DST_PLUGIN=%COMFYUI_ROOT%\custom_nodes\director_json_parser"
set "DST_WORKFLOWS_PARENT=%COMFYUI_ROOT%\user\default\workflows"
set "DST_WORKFLOWS=%DST_WORKFLOWS_PARENT%\Director_H3_Kit"

if not exist "%SRC_PLUGIN%\__init__.py" (
    echo [ERROR] Source plugin not found at "%SRC_PLUGIN%"
    exit /b 1
)

echo ============================================================================
echo PromptAssistant_H3_Kit Installer
echo   Kit Root     : %KIT_ROOT%
echo   ComfyUI Root : %COMFYUI_ROOT%
if "%USE_LINK%"=="1" (
    echo   Mode         : Directory Junction (--link^)
) else (
    echo   Mode         : Safe Copy (default^)
)
if "%DRY_RUN%"=="1" (
    echo   Dry-Run      : ON (no files will be modified^)
)
echo ============================================================================

if "%DRY_RUN%"=="1" (
    echo [DRY-RUN] Step 1: Ensure "%COMFYUI_ROOT%\custom_nodes" and "%DST_WORKFLOWS_PARENT%" exist.
    if "%USE_LINK%"=="1" (
        echo [DRY-RUN] Step 2: mklink /J "%DST_PLUGIN%" "%SRC_PLUGIN%"
        echo [DRY-RUN] Step 3: mklink /J "%DST_WORKFLOWS%" "%SRC_WORKFLOWS%"
    ) else (
        echo [DRY-RUN] Step 2: Copy "%SRC_PLUGIN%" -^> "%DST_PLUGIN%" (excluding __pycache__^)
        echo [DRY-RUN] Step 3: Copy "%SRC_WORKFLOWS%\*.json" -^> "%DST_WORKFLOWS%"
    )
    echo [DRY-RUN] Step 4: No Python core packages (torch/cuda/numpy^) will be modified.
    echo [DRY-RUN] Completed successfully.
    exit /b 0
)

if not exist "%COMFYUI_ROOT%\custom_nodes" mkdir "%COMFYUI_ROOT%\custom_nodes"
if not exist "%DST_WORKFLOWS_PARENT%" mkdir "%DST_WORKFLOWS_PARENT%"

if "%USE_LINK%"=="1" (
    if exist "%DST_PLUGIN%" (
        echo [SKIP] Plugin path already exists: "%DST_PLUGIN%"
    ) else (
        mklink /J "%DST_PLUGIN%" "%SRC_PLUGIN%"
        if errorlevel 1 exit /b 1
    )
    if exist "%DST_WORKFLOWS%" (
        echo [SKIP] Workflows path already exists: "%DST_WORKFLOWS%"
    ) else (
        mklink /J "%DST_WORKFLOWS%" "%SRC_WORKFLOWS%"
        if errorlevel 1 exit /b 1
    )
) else (
    if not exist "%DST_PLUGIN%" mkdir "%DST_PLUGIN%"
    robocopy "%SRC_PLUGIN%" "%DST_PLUGIN%" /E /XD __pycache__ /XF *.pyc *.pyo /NFL /NDL /NJH /NJS /NC /NS >nul
    if errorlevel 8 (
        echo [ERROR] Failed to copy director_json_parser plugin.
        exit /b 1
    )

    if not exist "%DST_WORKFLOWS%" mkdir "%DST_WORKFLOWS%"
    robocopy "%SRC_WORKFLOWS%" "%DST_WORKFLOWS%" *.json /NFL /NDL /NJH /NJS /NC /NS >nul
    if errorlevel 8 (
        echo [ERROR] Failed to copy workflow JSON files.
        exit /b 1
    )
)

echo [OK] Installed plugin    : %DST_PLUGIN%
echo [OK] Installed workflows : %DST_WORKFLOWS%
echo.
echo Next Steps:
echo   1. Prepare model weights according to setup\models_manifest.json (flagship_24g / balanced_16g / entry_8g).
echo   2. Export project_manifest.json or ZIP from the Prompt_assistant Director Workspace.
echo   3. Restart/refresh ComfyUI and open workflows under Director_H3_Kit\ (01_asset_gen -^> 03_h3_ref2va / 02_h3_fl2va -^> 04_rough_cut).
exit /b 0

:show_usage
echo Usage: install_deps.bat ^<COMFYUI_ROOT^> [--dry-run] [--link]
exit /b 1
