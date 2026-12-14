# Start llama.cpp llama-server on localhost for one GGUF model.
# Usage: powershell -File scripts\serve.ps1 [-Model models\SmolLM3-Q4_K_M.gguf] [-Port 8080] [-Ctx 8192] [-Parallel 1]
param(
    [string]$Model = "models\SmolLM3-Q4_K_M.gguf",
    [int]$Port = 8080,
    [int]$Ctx = 8192,
    [int]$Parallel = 1,
    [int]$Ngl = 99
)
$root = Split-Path -Parent $PSScriptRoot
$exe = Get-ChildItem (Join-Path $root "bin\llama") -Recurse -Filter llama-server.exe | Select-Object -First 1
if (-not $exe) { throw "llama-server.exe not found under bin\llama" }
& $exe.FullName -m (Join-Path $root $Model) --host 127.0.0.1 --port $Port -c $Ctx -np $Parallel -ngl $Ngl -fa on --jinja --seed 7 --no-webui
