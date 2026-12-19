#requires -Version 5.1
<#
.SYNOPSIS
    Set up Caramel-2 on Windows with an NVIDIA GPU (PyTorch port).

.DESCRIPTION
    Creates a Python 3.12 virtual environment, installs the dependencies plus
    PyTorch/safetensors, removes the unusable MLX package, downloads the model
    weights from Hugging Face and optionally generates a test clip.

    Run from the repository root:
        powershell -ExecutionPolicy Bypass -File .\setup_windows.ps1

.PARAMETER SkipWeights
    Do not download the ~2.4 GB model weights.

.PARAMETER SkipSmokeTest
    Do not generate a test clip after setup.
#>
[CmdletBinding()]
param(
    [switch]$SkipWeights,
    [switch]$SkipSmokeTest
)

$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot

function Test-Command([string]$Name) {
    return [bool](Get-Command $Name -ErrorAction SilentlyContinue)
}

function Invoke-Checked([string]$Exe, [string[]]$Arguments) {
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$Exe $($Arguments -join ' ') failed with exit code $LASTEXITCODE"
    }
}

Write-Host "Caramel-2 Windows / NVIDIA setup (PyTorch port)" -ForegroundColor Cyan

if (-not (Test-Command "git")) {
    throw "git was not found. Install Git for Windows (winget install Git.Git) and reopen PowerShell."
}
if (-not (Test-Command "uv")) {
    throw "uv was not found. Install uv (winget install astral-sh.uv) and reopen PowerShell."
}
if (-not (Test-Command "ffmpeg")) {
    Write-Warning "ffmpeg was not found. Install it with 'winget install Gyan.FFmpeg' and reopen PowerShell. Generation still works without it, but the Opus voice-conditioning mastering step is skipped and audio sounds slightly different."
}

$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    Write-Host "Creating Python 3.12 virtual environment in .venv ..."
    Invoke-Checked "uv" @("venv", "--python", "3.12", ".venv")
} else {
    Write-Host "Using existing virtual environment in .venv"
}
if (-not (Test-Path $python)) {
    throw "Failed to find $python after creating the virtual environment."
}

Write-Host "Installing requirements ..."
Invoke-Checked "uv" @("pip", "install", "--python", $python, "-r", "requirements.txt")

Write-Host "Removing mlx (it installs on Windows but its native DLL cannot load; this fork uses PyTorch) ..."
$previous = $ErrorActionPreference
$ErrorActionPreference = "Continue"
& uv pip uninstall --python $python mlx *> $null
$ErrorActionPreference = $previous

Write-Host "Installing PyTorch (uv selects the right CUDA/CPU wheel for this machine) ..."
Invoke-Checked "uv" @("pip", "install", "--python", $python, "torch", "--torch-backend=auto")
Invoke-Checked "uv" @("pip", "install", "--python", $python, "safetensors")

if (-not $SkipWeights) {
    Write-Host "Downloading model weights (~2.4 GB) from Hugging Face ..."
    Invoke-Checked $python @(
        "-c",
        "from huggingface_hub import snapshot_download; snapshot_download(repo_id='naklecha/caramel-2', allow_patterns=['config.json','tokenizer.json','model.safetensors','vocoder.safetensors','voices.safetensors'], local_dir='weights')"
    )
}

if (-not (Test-Path (Join-Path $PSScriptRoot "weights\model.safetensors"))) {
    Write-Warning "weights\model.safetensors is missing; run this script again without -SkipWeights before generating speech."
} else {
    Write-Host "Checking PyTorch/CUDA ..."
    Invoke-Checked $python @(
        "-c",
        "import torch; print('torch', torch.__version__, '| cuda available:', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only, generation will be very slow')"
    )

    if (-not $SkipSmokeTest) {
        Write-Host "Generating a test clip ..."
        Invoke-Checked $python @(
            "caramel_torch.py", "--best-of", "1", "-o", "hello.wav",
            "Hey, um... I'm Caramel. This is actually my voice."
        )
        Write-Host "Saved generations\hello.wav" -ForegroundColor Green
    }
}

Write-Host ""
Write-Host "Setup complete." -ForegroundColor Green
Write-Host "  CLI:  .venv\Scripts\python.exe caramel_torch.py -o line.wav `"Hey, um... I'm Caramel.`""
Write-Host "  Web:  .venv\Scripts\python.exe web.py   then open http://127.0.0.1:7860"
Write-Host "See WINDOWS.md for manual steps, options and troubleshooting."
