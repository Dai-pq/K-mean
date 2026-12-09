param(
    [ValidateSet('app', 'test')][string]$Mode = 'app',
    [string]$PythonPath
)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

# Prefer the project environment. A local override also supports a moved Python installation.
$candidates = @()
if ($PythonPath) { $candidates += $PythonPath }
$candidates += Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
$localConfig = Join-Path $PSScriptRoot '.python-path'
if (Test-Path -LiteralPath $localConfig) {
    $candidates += (Get-Content -LiteralPath $localConfig -Encoding UTF8 -Raw).Trim()
}
foreach ($name in @('python', 'python3', 'py')) {
    $command = Get-Command $name -ErrorAction SilentlyContinue
    if ($command) { $candidates += $command.Source }
}

$pythonRuntime = $null
foreach ($candidate in $candidates) {
    if (-not (Test-Path -LiteralPath $candidate)) { continue }
    try {
        $previousPreference = $ErrorActionPreference
        $ErrorActionPreference = 'Continue'
        $resolved = & $candidate -B -c 'import sys; print(sys.executable)' 2>$null
        if ($LASTEXITCODE -eq 0 -and $resolved) {
            $pythonRuntime = [string]($resolved | Select-Object -Last 1)
            break
        }
    } catch {
        continue
    } finally {
        $ErrorActionPreference = $previousPreference
    }
}
if (-not $pythonRuntime) {
    throw 'Python could not start. Recreate .venv or run: .\run.ps1 -PythonPath C:\path\to\python.exe'
}

$projectPackages = Join-Path $PSScriptRoot '.venv/Lib/site-packages'
$modulePaths = @($PSScriptRoot)
if (Test-Path -LiteralPath $projectPackages) { $modulePaths += $projectPackages }
if ($env:PYTHONPATH) { $modulePaths += $env:PYTHONPATH }
$env:PYTHONPATH = $modulePaths -join [System.IO.Path]::PathSeparator
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONDONTWRITEBYTECODE = '1'

Write-Host "Using Python: $pythonRuntime"
if ($Mode -eq 'test') {
    & $pythonRuntime -B -m unittest discover -s tests -v
} else {
    & $pythonRuntime -B -m streamlit run app.py --server.address 127.0.0.1 --server.headless true
}
exit $LASTEXITCODE
