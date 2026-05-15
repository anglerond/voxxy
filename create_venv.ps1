# Bootstrap script: create the 'vox' virtual environment and install uv into it.
# All other project dependencies are handled by installer.py through uv.
# Run from PowerShell with: .\create_venv.ps1

$ErrorActionPreference = 'Stop'

$pythonCmd = 'python'
$venvDir = 'vox'

if (-not (Get-Command $pythonCmd -ErrorAction SilentlyContinue)) {
    Write-Error "Error: python executable not found in PATH."
    exit 1
}

$pythonVersion = & $pythonCmd --version 2>&1
Write-Host "Using $pythonVersion"

$venvPath = Join-Path (Get-Location) $venvDir
$activateScript = Join-Path $venvPath 'Scripts\Activate.ps1'

if (-not (Test-Path $venvPath)) {
    Write-Host "Creating virtual environment '$venvDir'..."
    & $pythonCmd -m venv $venvDir
} else {
    Write-Host "Virtual environment '$venvDir' already exists."
}

if (-not (Test-Path $activateScript)) {
    Write-Error "Error: activation script not found in the vox virtual environment."
    exit 1
}

Write-Host "Activating vox virtual environment..."
. $activateScript

if ($env:VIRTUAL_ENV -ne $venvPath) {
    Write-Error "Error: failed to activate vox virtual environment."
    exit 1
}

python -m pip install --upgrade pip
python -m pip install uv

Write-Host ""
Write-Host "Bootstrap complete. uv is installed in '$venvDir'."
Write-Host "Next: with vox active, run 'python installer.py' to install/update project deps."
Write-Host "To re-activate vox in future shells: .\$venvDir\Scripts\Activate.ps1"
