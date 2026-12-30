@echo off
if exist "%~dp0..\target\release\antigravity-codebase-rag.exe" (
    "%~dp0..\target\release\antigravity-codebase-rag.exe" mcp
    exit /b %ERRORLEVEL%
)
set PYTHONPATH=%~dp0..
"%~dp0..\.venv\Scripts\python.exe" -m antigravity_rag.mcp_server
