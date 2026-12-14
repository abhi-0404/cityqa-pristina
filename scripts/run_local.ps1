# Windows equivalent of run_all.sh (development laptop).
#   powershell -File scripts\run_local.ps1 [-Data data\raw] [-Questions data\raw\Test.csv] [-Out submissions\sub.md] [-Limit 0] [-Work data\work]
param(
    [string]$Data = "data\raw",
    [string]$Questions = "",
    [string]$Out = "submissions\submission.md",
    [string]$Model = "models\Qwen3.5-2B-Q4_K_M.gguf",
    [int]$Workers = 1,
    [int]$Limit = 0,
    [string]$Work = "data\work"
)
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
if (-not $Questions) { $Questions = Join-Path $Data "Test.csv" }
$env:PYTHONPATH = "src"
$env:HF_HUB_OFFLINE = "1"
& .venv\Scripts\python.exe scripts\check_model.py $Model
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
$server = Start-Process powershell -ArgumentList "-NoProfile", "-File", "scripts\serve.ps1", "-Model", $Model, "-Ctx", (4096 * $Workers), "-Parallel", $Workers -PassThru -WindowStyle Hidden
try {
    $healthy = $false
    for ($i = 0; $i -lt 300; $i++) {
        try { if ((Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8080/health -TimeoutSec 2).StatusCode -eq 200) { $healthy = $true; break } } catch {}
        Start-Sleep -Seconds 1
    }
    if (-not $healthy) { Write-Error "llama-server did not become healthy"; exit 1 }
    & .venv\Scripts\python.exe -W ignore -m cityqa.run --data $Data --questions $Questions --out $Out --work $Work --workers $Workers --limit $Limit --resume
} finally {
    Get-CimInstance Win32_Process -Filter "ParentProcessId=$($server.Id)" | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
    Stop-Process -Id $server.Id -Force -ErrorAction SilentlyContinue
}
