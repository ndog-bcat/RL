@echo off
cd /d "%~dp0"
if exist "%USERPROFILE%\miniconda3\envs\rl_proj\python.exe" (
    "%USERPROFILE%\miniconda3\envs\rl_proj\python.exe" -m dynamics.collector %*
) else (
    python -m dynamics.collector %*
)
if errorlevel 1 pause
