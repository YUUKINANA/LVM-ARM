@echo off
REM VLM+Robotic Arm Web Platform Startup Script
echo ========================================
echo    VLM+Robotic Arm Web Platform
echo ========================================

REM Load API Key from .env file
if exist .env (
    for /f "tokens=*" %%a in (.env) do set %%a
)

REM Set UTF-8 encoding for console
chcp 65001 >nul
set PYTHONIOENCODING=utf-8

REM Start FastAPI service
echo Starting service...
echo Access: http://localhost:8000
echo Video stream: http://localhost:8000/video_feed
echo Press Ctrl+C to stop
echo.
python -m uvicorn web:app --reload --host 0.0.0.0 --port 8000

