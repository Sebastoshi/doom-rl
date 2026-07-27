@echo off
cd /d "%~dp0"
.venv\Scripts\python.exe train_long.py --resume --until 07:00
