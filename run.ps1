param(
    [int]$Port = 8020
)

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot
python -m uvicorn backend.main:app --host 127.0.0.1 --port $Port
