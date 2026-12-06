@echo off
cd /d "%~dp0"
"%USERPROFILE%\miniconda3\envs\rl_proj\python.exe" -m dynamics.analyze_recording %*
