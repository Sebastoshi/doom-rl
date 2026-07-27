@echo off
type nul > "%~dp0runs1m1\STOP"
echo Pause requested. Training will checkpoint and stop within a few seconds.
timeout /t 3 >nul
