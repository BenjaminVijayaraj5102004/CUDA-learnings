@echo off
setlocal EnableDelayedExpansion
set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"

if /I "%~1"=="quantize" (
    shift
    set "ARGS="
    :qloop
    if "%~1"=="" goto qdone
    set "ARGS=!ARGS! %1"
    shift
    goto qloop
    :qdone
    wsl --cd "%ROOT%" /home/benju/vllm-env/bin/python python/lw_hf.py !ARGS! --quantize-only
    exit /b %ERRORLEVEL%
)

if /I "%~1"=="hf" (
    shift
    set "ARGS="
    :hloop
    if "%~1"=="" goto hdone
    set "ARGS=!ARGS! %1"
    shift
    goto hloop
    :hdone
    wsl --cd "%ROOT%" /home/benju/vllm-env/bin/python python/lw_hf.py !ARGS!
    exit /b %ERRORLEVEL%
)

wsl --cd "%ROOT%" ./bin/lw_cli %*
exit /b %ERRORLEVEL%
