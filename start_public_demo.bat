@echo off
REM Double-click to put the model online: starts the model server and a free Cloudflare https link,
REM writes the link into the website config and pushes it to GitHub (Vercel updates in ~30 s).
REM Keep this window open during the demo / evaluation. Closing it takes the model offline.
cd /d "%~dp0"
set PYTHONIOENCODING=utf8
.venv\Scripts\python.exe scripts\public_demo.py
pause
