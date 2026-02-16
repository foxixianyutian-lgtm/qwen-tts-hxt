param(
    [string]$PythonExe = "python",
    [string]$VenvDir = ".venv"
)

$ErrorActionPreference = "Stop"

function Resolve-TorchFlavor {
    if ($env:QWEN_TTS_TORCH_FLAVOR) {
        return $env:QWEN_TTS_TORCH_FLAVOR.ToLowerInvariant()
    }
    if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
        return "cu128"
    }
    return "cpu"
}

function Install-TorchRuntime {
    param(
        [Parameter(Mandatory = $true)]
        [string]$PythonPath,
        [Parameter(Mandatory = $true)]
        [string]$Flavor
    )

    if ($Flavor -eq "skip") {
        Write-Host "[setup] Skipping torch install (QWEN_TTS_TORCH_FLAVOR=skip)."
        return
    }

    if ($Flavor -eq "cu128") {
        Write-Host "[setup] Installing CUDA torch runtime (cu128)."
        & $PythonPath -m pip install --upgrade --index-url https://download.pytorch.org/whl/cu128 torch==2.10.0+cu128 torchaudio==2.10.0+cu128
        return
    }

    if ($Flavor -eq "cpu") {
        Write-Host "[setup] Installing CPU torch runtime."
        & $PythonPath -m pip install --upgrade --index-url https://download.pytorch.org/whl/cpu torch==2.10.0+cpu torchaudio==2.10.0+cpu
        return
    }

    throw "Unsupported QWEN_TTS_TORCH_FLAVOR: $Flavor (supported: auto via empty, cu128, cpu, skip)"
}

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
    $torchFlavor = Resolve-TorchFlavor
    Install-TorchRuntime -PythonPath $venvPython -Flavor $torchFlavor
    & $venvPython -m pip install -r "requirements.txt"
}
finally {
    Pop-Location
}
