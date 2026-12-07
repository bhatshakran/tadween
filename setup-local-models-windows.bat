@echo off
where ollama >nul 2>nul
if errorlevel 1 (
  echo Ollama was not found. Install Ollama first, then run this file again.
  pause
  exit /b 1
)
echo Downloading local handwriting model...
ollama pull qwen3-vl:8b
echo Downloading local notes model...
ollama pull qwen3:14b
echo Downloading local editing model...
ollama pull qwen3:8b
echo Local models are ready.
pause
