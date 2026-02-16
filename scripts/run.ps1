param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$AppArgs
)

$ErrorActionPreference = "Stop"
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$repoRoot = Resolve-Path (Join-Path $scriptDir "..")

& (Join-Path $scriptDir "setup.ps1")

$venvPython = Join-Path $repoRoot ".venv\\Scripts\\python.exe"
if (-not (Test-Path $venvPython)) {
    throw "Virtualenv python not found: $venvPython"
}

if (-not (Get-Command sox -ErrorAction SilentlyContinue)) {
    $wingetSoxDir = Join-Path $env:LOCALAPPDATA "Microsoft\\WinGet\\Packages\\ChrisBagwell.SoX_Microsoft.Winget.Source_8wekyb3d8bbwe\\sox-14.4.2"
    $wingetSoxExe = Join-Path $wingetSoxDir "sox.exe"
    if (Test-Path $wingetSoxExe) {
        $env:PATH = "$wingetSoxDir;$env:PATH"
    }
}

& $venvPython (Join-Path $repoRoot "launch_webui.py") @AppArgs
