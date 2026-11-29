@echo off
set PYTHONPATH=%~dp0..
"%~dp0..\.venv\Scripts\python.exe" -m antigravity_rag.mcp_server
