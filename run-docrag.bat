@echo off
rem DocRAG launcher. Examples:
rem   run-docrag.bat index
rem   run-docrag.bat ask "What is in my documents about boilers?"
rem   run-docrag.bat serve
setlocal
cd /d "%~dp0"
py docrag.py %*
endlocal
