# Set up wake word training, separately from the app. See training/README.md.
#
#   .\training\setup.ps1 -Full        # everything training needs
#   .\training\setup.ps1              # leaves out the 17 GB of negative examples

param([switch]$Full)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$py = Join-Path $root "training\.venv\Scripts\python.exe"
$data = Join-Path $root "training\data"

# PowerShell carries on after a program fails, so every step checks.
function Invoke-Step([string]$name, [scriptblock]$command) {
    Write-Host $name
    & $command
    if ($LASTEXITCODE) { throw "failed: $name" }
}

# --- 1. virtualenv ----------------------------------------------------------
if (-not (Test-Path $py)) {
    Invoke-Step "creating training venv (3.14)" {
        py -3.14 -m venv (Join-Path $root "training\.venv")
    }
}

Invoke-Step "updating pip" { & $py -m pip install --quiet --upgrade pip }

# openWakeWord uses acoustics, onnxscript and deep-phonemizer without declaring
# them. acoustics 0.2.6 imports a function that scipy removed in 1.17.
Invoke-Step "installing the training stack" {
    & $py -m pip install --quiet torch torchaudio torchinfo torchmetrics `
        speechbrain audiomentations torch-audiomentations pronouncing mutagen `
        openwakeword datasets acoustics onnx onnxscript deep-phonemizer "scipy<1.17"
}

# After the rest, to replace the CPU build that PyPI serves on Windows. RTX 50
# cards need cu128 or newer, and cu130 is the one that has torch 2.13.
Invoke-Step "replacing CPU torch with the CUDA build (about 3 GB)" {
    & $py -m pip install --quiet --upgrade --index-url https://download.pytorch.org/whl/cu130 `
        torch torchaudio
}
& $py -c "import torch; print('  torch', torch.__version__, 'cuda:', torch.cuda.is_available())"

# --- 2. piper sample generator ----------------------------------------------
$piper = Join-Path $root "training\piper-sample-generator"
if (-not (Test-Path $piper)) {
    Invoke-Step "cloning piper-sample-generator" {
        git clone --depth 1 https://github.com/rhasspy/piper-sample-generator $piper
    }
}
Invoke-Step "installing piper-tts" { & $py -m pip install --quiet piper-tts }

Copy-Item (Join-Path $root "training\adapter\generate_samples.py") `
    (Join-Path $piper "generate_samples.py") -Force

$ckpt = Join-Path $piper "models\en_US-libritts_r-medium.pt"
if (-not (Test-Path $ckpt)) {
    Invoke-Step "downloading voice checkpoint (204 MB)" {
        curl.exe -fsSL -o $ckpt `
            "https://github.com/rhasspy/piper-sample-generator/releases/download/v2.0.0/en_US-libritts_r-medium.pt"
    }
}

# --- 3. training data --------------------------------------------------------
New-Item -ItemType Directory -Force -Path $data | Out-Null
# The trainer creates its own folder in here, and fails if this one is missing.
New-Item -ItemType Directory -Force -Path (Join-Path $root "training\output") | Out-Null

Invoke-Step "fetching impulse responses and validation features" {
    & $py -c @"
from huggingface_hub import hf_hub_download, snapshot_download
snapshot_download('davidscripka/MIT_environmental_impulse_responses',
                  repo_type='dataset', local_dir=r'$data\rirs')
hf_hub_download('davidscripka/openwakeword_features', 'validation_set_features.npy',
                repo_type='dataset', local_dir=r'$data')
"@
}

Invoke-Step "fetching and extracting AudioSet background audio (about 3.2 GB)" {
    & $py (Join-Path $root "training\prepare_background.py")
}

# The trainer expects these inside its own package.
Invoke-Step "downloading openWakeWord's own models" {
    & $py -c "import openwakeword.utils as u; u.download_models()"
}

if (-not $Full) {
    Write-Host "`nSkipped the 17 GB of negative examples, which training needs."
    Write-Host "Run this again with -Full to download them."
    exit
}
Invoke-Step "fetching negative examples (17 GB, this takes a while)" {
    & $py -c @"
from huggingface_hub import hf_hub_download
hf_hub_download('davidscripka/openwakeword_features',
                'openwakeword_features_ACAV100M_2000_hrs_16bit.npy',
                repo_type='dataset', local_dir=r'$data')
"@
}
Write-Host "`nReady to train. training\README.md has the command."
