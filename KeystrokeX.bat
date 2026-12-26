@echo off
rem KeystrokeX を起動する（GUI）
cd /d "%~dp0"
if exist ".venv\Scripts\pythonw.exe" (
  start "" ".venv\Scripts\pythonw.exe" -m keystrokex
) else (
  echo .venv がありません。README のセットアップ手順を実行してください。
  pause
)
