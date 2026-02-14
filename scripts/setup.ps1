param(
    [string]$PythonExe = "python",
    [string]$VenvDir = ".venv"
)

$ErrorActionPreference = "Stop"
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$repoRoot = Resolve-Path (Join-Path $scriptDir "..")
Push-Location $repoRoot

try {
    if (-not (Get-Command $PythonExe -ErrorAction SilentlyContinue)) {
        throw "Python executable not found: $PythonExe"
    }

    if (-not (Test-Path $VenvDir)) {
        & $PythonExe -m venv $VenvDir
    }

    $venvPython = Join-Path $VenvDir "Scripts\\python.exe"
    if (-not (Test-Path $venvPython)) {
        throw "Virtualenv python not found: $venvPython"
    }

    & $venvPython -m pip install --upgrade pip
    & $venvPython -m pip install -r "requirements.txt"
}
finally {
    Pop-Location
}
