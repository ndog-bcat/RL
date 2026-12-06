@echo off
cd /d "%~dp0"
if exist "%USERPROFILE%\miniconda3\envs\rl_proj\python.exe" (
    "%USERPROFILE%\miniconda3\envs\rl_proj\python.exe" -m dynamics.test_motor %*
) else (
    python -m dynamics.test_motor %*
)
if errorlevel 1 pause
