# DocRAG Windows setup check. Run from this folder in PowerShell:
#   .\install-windows.ps1
# It only creates C:\doc if missing and reports what is present.
# It does not install software or change system settings.
$ErrorActionPreference = "Continue"

if (-not (Test-Path "C:\doc")) {
    New-Item -ItemType Directory -Path "C:\doc" | Out-Null
    Write-Host "Created C:\doc - put documents there."
} else {
    Write-Host "C:\doc exists."
}

$py = Get-Command py -ErrorAction SilentlyContinue
if ($py) {
    Write-Host ("Python: " + (& py --version))
} else {
    Write-Host "Python launcher 'py' not found - install Python 3.11+ from python.org"
}

try {
    $r = Invoke-WebRequest -Uri "http://127.0.0.1:11434" -TimeoutSec 3 -UseBasicParsing
    Write-Host "Ollama reachable on 127.0.0.1:11434"
    Write-Host "Models needed:  ollama pull nomic-embed-text ; ollama pull llama3.1:8b"
} catch {
    Write-Host "Ollama not reachable - DocRAG will use fallback embeddings and extractive answers."
    Write-Host "For full quality install Ollama from https://ollama.com"
}

Write-Host ""
Write-Host "Next:  .\run-docrag.bat index"
Write-Host "Then:  .\run-docrag.bat serve   (http://127.0.0.1:8765)"
