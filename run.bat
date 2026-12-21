@echo off
rem Double-click launcher for run.ps1. Any arguments are passed on, for example: run.bat -Action test
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run.ps1" %*
if errorlevel 1 pause
