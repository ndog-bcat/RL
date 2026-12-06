@echo off
cd /d "%~dp0"
if exist "%USERPROFILE%\miniconda3\envs\rl_proj\python.exe" (
    "%USERPROFILE%\miniconda3\envs\rl_proj\python.exe" -m dynamics.calibrate_pwm --hardware %*
) else (
    python -m dynamics.calibrate_pwm --hardware %*
)
if errorlevel 1 pause
