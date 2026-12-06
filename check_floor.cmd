@echo off
cd /d "%~dp0"
if exist "%USERPROFILE%\miniconda3\envs\rl_proj\python.exe" (
    "%USERPROFILE%\miniconda3\envs\rl_proj\python.exe" scripts\check_floor.py %*
) else (
    python scripts\check_floor.py %*
)
if errorlevel 1 pause
