@echo off
cd /d "%~dp0"
if exist "%USERPROFILE%\miniconda3\envs\rl_proj\python.exe" (
    "%USERPROFILE%\miniconda3\envs\rl_proj\python.exe" -m dynamics.collector --hardware %*
) else (
    python -m dynamics.collector --hardware %*
)
if errorlevel 1 pause
