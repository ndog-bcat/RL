@echo off
cd /d "%~dp0"
if exist "%USERPROFILE%\miniconda3\envs\rl_proj\python.exe" (
    "%USERPROFILE%\miniconda3\envs\rl_proj\python.exe" scripts\check_aruco.py --camera 0 --backend msmf --dictionary DICT_4X4_50 %*
) else (
    python scripts\check_aruco.py --camera 0 --backend msmf --dictionary DICT_4X4_50 %*
)
if errorlevel 1 pause
