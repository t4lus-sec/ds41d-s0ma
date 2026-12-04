<#
.SYNOPSIS
  Plug-and-play Windows setup for ds41d-s0ma (0xSero 2.7 bpw EXL3 on RTX PRO 6000 Blackwell + 128 GB RAM).
.DESCRIPTION
  Native Windows equivalent of scripts/install_sero.sh. Every step is resumable.
.PARAMETER SeroDir
  Path to an already-downloaded 0xSero/DeepSeek-V4.1-Flash-1017-EXL3-2.7bpw directory (or HF cache snapshot).
.PARAMETER Weights
  Override checkpoint directory (official or standalone Sero). Defaults to standalone Sero.
.PARAMETER Bank
  Output directory for the packed Sero expert bank (default: models\sero-bank).
.PARAMETER MaxContext
  Context window in tokens (default: 262144; use 1048576 for 1M).
.PARAMETER VramReserve
  Optional GiB of VRAM to reserve for another local GPU process.
.PARAMETER HostGib
  Optional fixed host_gib override in config.local.json (e.g. 96). Default: "auto".
.PARAMETER MtpK2
  Also quantize the 3-layer DSpark drafter to EXL3 K2 (~5 min, +speed).
.PARAMETER NoStart
  Finish build/setup without starting the background server.
.PARAMETER CudaHome
  Explicit CUDA Toolkit 13.x directory (auto-detected if omitted).
.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\install_sero_windows.ps1 -SeroDir D:\models\DeepSeek-V4.1-Flash-1017-EXL3-2.7bpw -MtpK2
#>
[CmdletBinding()]
param(
  [string]$SeroDir = "",
  [string]$Weights = "",
  [string]$Bank = "",
  [int]$MaxContext = 262144,
  [string]$VramReserve = "",
  [int]$HostGib = 0,
  [switch]$MtpK2,
  [switch]$NoStart,
  [string]$CudaHome = ""
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

function Write-Step([string]$Msg) {
  Write-Host "`n========================================================================" -ForegroundColor Cyan
  Write-Host "== $Msg" -ForegroundColor Cyan
  Write-Host "========================================================================" -ForegroundColor Cyan
}

function Invoke-Checked([string]$Exe, [string[]]$ArgsList) {
  & $Exe @ArgsList
  if ($LASTEXITCODE -ne 0) {
    throw "Command failed (exit $LASTEXITCODE): $Exe $($ArgsList -join ' ')"
  }
}

$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
if (-not $Bank) { $Bank = Join-Path $Root "models\sero-bank" }

Write-Step "1/7 Preflight checks"
if (-not (Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue)) {
  throw "nvidia-smi.exe not found. Install NVIDIA driver R615+ (or latest Blackwell driver)."
}
$gpuLine = (& nvidia-smi.exe --query-gpu=name,driver_version,memory.total,driver_model.current --format=csv,noheader | Select-Object -First 1)
Write-Host "GPU: $gpuLine"
if ($gpuLine -match "WDDM") {
  Write-Host "NOTE: GPU is in WDDM mode. If another GPU/iGPU drives your monitor, switching the RTX PRO 6000 to TCC mode (Admin: 'nvidia-smi -dm 1' + reboot) eliminates WDDM kernel-launch latency." -ForegroundColor Yellow
}

if (-not (Get-Command cmake.exe -ErrorAction SilentlyContinue)) {
  throw "cmake.exe not found in PATH. Install CMake 3.24+ (https://cmake.org/download/ or winget install Kitware.CMake)."
}

$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
  if (-not (Test-Path $vswhere)) {
    throw "Visual Studio 2022 C++ Build Tools not found. Install Visual Studio 2022 with 'Desktop development with C++'."
  }
  $vsPath = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
  if (-not $vsPath) {
    throw "Visual Studio C++ x64 toolset not found. Install 'Desktop development with C++' in Visual Studio Installer."
  }
  Write-Host "MSVC toolset: $vsPath"
}

if (-not $CudaHome) {
  if ($env:CUDA_HOME) { $CudaHome = $env:CUDA_HOME }
  elseif ($env:CUDA_PATH) { $CudaHome = $env:CUDA_PATH }
  else {
    $cudaBase = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA"
    if (Test-Path (Join-Path $cudaBase "v13.4")) {
      $CudaHome = Join-Path $cudaBase "v13.4"
    } elseif (Test-Path $cudaBase) {
      $cand = Get-ChildItem -Path $cudaBase -Directory -Filter "v13.*" | Sort-Object Name -Descending | Select-Object -First 1
      if ($cand) { $CudaHome = $cand.FullName }
    }
  }
}
$Nvcc = if ($CudaHome) { Join-Path $CudaHome "bin\nvcc.exe" } else { "" }
if (-not $Nvcc -or -not (Test-Path $Nvcc)) {
  throw "CUDA Toolkit 13.4 nvcc.exe not found. Install CUDA Toolkit 13.4+ or pass -CudaHome."
}
Write-Host "CUDA: $CudaHome"

$ramBytes = (Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory
$ramGiB = [math]::Floor($ramBytes / 1GB)
Write-Host "System RAM: ${ramGiB} GiB"
if ($ramGiB -lt 112) {
  Write-Warning "${ramGiB} GiB RAM detected; 128 GiB+ is recommended so the full Sero bank fits in VRAM + RAM."
}

function Resolve-SeroDir([string]$P) {
  $P = $P.Trim().Trim('"').TrimEnd('\', '/')
  $full = (Resolve-Path -LiteralPath $P).ProviderPath
  if (Test-Path -LiteralPath (Join-Path $full "exl3_moe_plan.json")) { return $full }
  $snaps = Join-Path $full "snapshots"
  if (Test-Path -LiteralPath $snaps) {
    foreach ($d in Get-ChildItem -LiteralPath $snaps -Directory) {
      if (Test-Path -LiteralPath (Join-Path $d.FullName "exl3_moe_plan.json")) {
        return $d.FullName
      }
    }
  }
  throw "-SeroDir does not contain exl3_moe_plan.json (and no snapshots\*\exl3_moe_plan.json): $full"
}

if ($SeroDir) {
  $SeroDir = Resolve-SeroDir $SeroDir
  Write-Host "Using local 0xSero quant directory: $SeroDir"
}

$StandaloneSero = $false
if ($Weights) {
  $Weights = [System.IO.Path]::GetFullPath($Weights)
  if (Test-Path (Join-Path $Weights "exl3_moe_plan.json")) {
    $StandaloneSero = $true
    if (-not $SeroDir) { $SeroDir = $Weights }
  }
} elseif ($SeroDir) {
  $Weights = $SeroDir
  $StandaloneSero = $true
} elseif (Test-Path (Join-Path $Root "models\DeepSeek-V4.1-Flash-1017\model.safetensors.index.json")) {
  $Weights = [System.IO.Path]::GetFullPath((Join-Path $Root "models\DeepSeek-V4.1-Flash-1017"))
  $StandaloneSero = $false
} else {
  $SeroDir = [System.IO.Path]::GetFullPath((Join-Path $Root "models\DeepSeek-V4.1-Flash-1017-EXL3-2.7bpw"))
  $Weights = $SeroDir
  $StandaloneSero = $true
}
$Bank = [System.IO.Path]::GetFullPath($Bank)
Write-Host "Weights: $Weights | Sero bank: $Bank | Standalone Sero: $StandaloneSero"

Write-Step "2/7 Python 3.12 environments (.venv and .venv-assets)"
function Ensure-Venv([string]$Dir) {
  $py = Join-Path $Dir "Scripts\python.exe"
  if (Test-Path $py) {
    & $py -m pip --version *> $null
    if ($LASTEXITCODE -eq 0) { return $py }
  }
  if (Get-Command uv.exe -ErrorAction SilentlyContinue) {
    Invoke-Checked uv.exe @("venv", "--seed", "--python", "3.12", $Dir)
    return $py
  }
  if (Get-Command py.exe -ErrorAction SilentlyContinue) {
    Invoke-Checked py.exe @("-3.12", "-m", "venv", $Dir)
    return $py
  }
  $sysPy = Get-Command python.exe -ErrorAction SilentlyContinue
  if ($sysPy) {
    $v = & python.exe -c "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}')"
    if ($v.Trim() -eq "3.12") {
      Invoke-Checked python.exe @("-m", "venv", $Dir)
      return $py
    }
  }
  throw "Install uv (https://docs.astral.sh/uv/) or Python 3.12 (https://www.python.org/downloads/)."
}

$VenvPy = Ensure-Venv (Join-Path $Root ".venv")
Invoke-Checked $VenvPy @("-m", "pip", "install", "--disable-pip-version-check", "-r", (Join-Path $Root "requirements.txt"))
Invoke-Checked $VenvPy @("-c", "import fastapi, tokenizers, huggingface_hub; print('API environment OK')")

$AssetPy = Ensure-Venv (Join-Path $Root ".venv-assets")
Invoke-Checked $AssetPy @("-m", "pip", "install", "--disable-pip-version-check", "-r", (Join-Path $Root "requirements-assets-windows.txt"))
Invoke-Checked $AssetPy @("-c", "import torch; print('asset environment OK: torch', torch.__version__, 'cuda:', torch.cuda.is_available())")

Write-Step "3/7 Configure config.local.json"
$vramArg = if ($VramReserve) { $VramReserve } else { "-" }
@'
import json, sys
from pathlib import Path
cfg_path = Path(sys.argv[1])
weights, bank, max_ctx, vram_res, host_gib = sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5], int(sys.argv[6])
cfg = json.loads(cfg_path.read_text(encoding='utf-8')) if cfg_path.exists() else {}
cfg['weights'] = weights
cfg['experts'] = 'sero'
cfg['sero_bank'] = bank
cfg['max_context'] = max_ctx
if vram_res and vram_res != '-':
    cfg['vram_reserve_gib'] = vram_res
if host_gib > 0:
    cfg['host_gib'] = host_gib
cfg_path.write_text(json.dumps(cfg, indent=2) + '\n', encoding='utf-8', newline='\n')
print(f'Wrote {cfg_path}:\n' + cfg_path.read_text(encoding='utf-8').strip())
'@ | & $VenvPy - (Join-Path $Root "config.local.json") $Weights $Bank "$MaxContext" $vramArg "$HostGib"
if ($LASTEXITCODE -ne 0) { throw "Failed writing config.local.json" }

if ($StandaloneSero) {
  Write-Step "4/7 Standalone 0xSero checkpoint & Engram shards"
  @'
import json, sys
from pathlib import Path
dest = Path(sys.argv[1])
lock = json.loads(Path(sys.argv[2]).read_text(encoding='utf-8'))
engram_files = {f['path']: f['size'] for f in lock['files']
                if f['path'] in ('model-00047-of-00048.safetensors', 'model-00048-of-00048.safetensors')}
if not (dest / 'exl3_moe_plan.json').is_file() or not (dest / 'model.safetensors.index.json').is_file():
    from huggingface_hub import snapshot_download
    dest.mkdir(parents=True, exist_ok=True)
    print(f'Downloading 0xSero/DeepSeek-V4.1-Flash-1017-EXL3-2.7bpw (~199 GB) into {dest}...', flush=True)
    snapshot_download('0xSero/DeepSeek-V4.1-Flash-1017-EXL3-2.7bpw', local_dir=dest, max_workers=8)
missing = [fn for fn, sz in sorted(engram_files.items())
           if not (dest / fn).is_file() or (dest / fn).stat().st_size != sz]
if not missing:
    print(f'Standalone 0xSero checkpoint + both Engram shards already present at {dest}.', flush=True)
else:
    from huggingface_hub import snapshot_download
    print(f'Fetching missing Engram shard(s) only ({", ".join(missing)}) from {lock["repo"]} @ {lock["revision"]}...', flush=True)
    snapshot_download(lock['repo'], revision=lock['revision'], local_dir=dest, allow_patterns=missing, max_workers=8)
    still = [fn for fn, sz in sorted(engram_files.items())
             if not (dest / fn).is_file() or (dest / fn).stat().st_size != sz]
    if still:
        raise SystemExit(f'Engram shard download incomplete: {still}')
    print(f'Engram shards ready in {dest}.', flush=True)
'@ | & $VenvPy - $Weights (Join-Path $Root "scripts\assets\hf-lfs.json")
  if ($LASTEXITCODE -ne 0) { throw "Checkpoint/Engram fetch failed" }
} else {
  Write-Step "4/7 Official DeepSeek-V4.1-Flash-1017 checkpoint (~510 GB, resumable)"
  & $VenvPy (Join-Path $Root "scripts\download.py") --verify-only --weights $Weights *> $null
  if ($LASTEXITCODE -eq 0) {
    Write-Host "Official checkpoint already verified at $Weights."
  } else {
    Invoke-Checked $VenvPy @((Join-Path $Root "scripts\download.py"), "--weights", $Weights)
  }
}

Write-Step "5/7 Pack 0xSero 2.7 bpw EXL3 routed experts + dense tensors"
$srcArgs = @()
if ($SeroDir) { $srcArgs = @("--source", $SeroDir) }
if ((Test-Path (Join-Path $Bank "records-mixed.tsv")) -and (Test-Path (Join-Path $Bank "receipts.json")) -and (Test-Path (Join-Path $Bank "mixed-p80.placement"))) {
  Write-Host "Routed expert bank already present at $Bank."
} else {
  Invoke-Checked $VenvPy (@((Join-Path $Root "scripts\sero_bank.py"), "fetch", $Bank) + $srcArgs)
}
$DenseDir = Join-Path $Bank "dense"
if ((Test-Path (Join-Path $DenseDir "dense.json")) -and (Test-Path (Join-Path $DenseDir "dense.bin"))) {
  Write-Host "Dense EXL3 bank already present at $DenseDir."
} else {
  Invoke-Checked $VenvPy (@((Join-Path $Root "scripts\sero_bank.py"), "dense", $DenseDir) + $srcArgs)
}

Write-Step "6/7 Build ds41d.exe, components, and engine assets (scripts\build_windows.ps1)"
& (Join-Path $Root "scripts\build_windows.ps1") -CudaHome $CudaHome
if ($LASTEXITCODE -ne 0) { throw "Windows build failed" }

if ($MtpK2) {
  Write-Step "6b/7 Optional: Quantize DSpark drafter to EXL3 K2 (models\mtp-k2)"
  $MtpDir = Join-Path $Root "models\mtp-k2"
  if ((Test-Path (Join-Path $MtpDir "records-mtp.tsv")) -and (Test-Path (Join-Path $MtpDir "receipts.json"))) {
    Write-Host "MTP K2 bank already present at $MtpDir."
  } else {
    $ExlPy = Ensure-Venv (Join-Path $Root ".venv-exl3")
    Invoke-Checked $ExlPy @("-m", "pip", "install", "--disable-pip-version-check", "torch", "--index-url", "https://download.pytorch.org/whl/cu130")
    Invoke-Checked $ExlPy @("-m", "pip", "install", "--disable-pip-version-check", "exllamav3", "safetensors", "numpy")
    Invoke-Checked $ExlPy @((Join-Path $Root "scripts\mtp_bank.py"), "quantize", $MtpDir, "--weights", $Weights, "--k", "2")
  }
}

if (-not $NoStart) {
  Write-Step "7/7 Start ds41d Windows background server"
  Invoke-Checked $VenvPy @((Join-Path $Root "scripts\run.py"), "start")
  Write-Host ""
  Write-Host "ds41d-s0ma is up at http://127.0.0.1:18087/v1 (model: deepseek-v4.1-flash-1017)" -ForegroundColor Green
  Write-Host "Logs / status / stop:"
  Write-Host "  .venv\Scripts\python.exe scripts\run.py logs"
  Write-Host "  .venv\Scripts\python.exe scripts\run.py status"
  Write-Host "  .venv\Scripts\python.exe scripts\run.py stop"
} else {
  Write-Step "7/7 Done (-NoStart)"
  Write-Host "Start anytime with: .venv\Scripts\python.exe scripts\run.py start"
}
