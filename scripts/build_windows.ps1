<#
.SYNOPSIS
  Build ds41d.exe and all CUDA/C++ components natively on Windows into build\dist.
.DESCRIPTION
  Native Windows equivalent of scripts/build.sh.
  Requirements:
    - Visual Studio 2022 (Desktop development with C++ / MSVC v143 x64 toolset)
    - CUDA Toolkit 13.4+ (nvcc.exe)
    - CMake 3.24+ (in PATH; Ninja optional for faster builds)
    - Python 3.12 environments .venv and .venv-assets (created by scripts\install_sero_windows.ps1)
.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\build_windows.ps1
#>
[CmdletBinding()]
param(
  [string]$Weights = "",
  [string]$Assets = "",
  [string]$Build = "",
  [int]$Jobs = [Environment]::ProcessorCount,
  [string]$CudaHome = "",
  [string]$Generator = ""
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

function Write-Step([string]$Msg) {
  Write-Host "`n== $Msg" -ForegroundColor Cyan
}

function Invoke-Checked([string]$Exe, [string[]]$ArgsList) {
  & $Exe @ArgsList
  if ($LASTEXITCODE -ne 0) {
    throw "Command failed (exit $LASTEXITCODE): $Exe $($ArgsList -join ' ')"
  }
}

function Import-MsvcEnv {
  if (Get-Command cl.exe -ErrorAction SilentlyContinue) {
    return
  }
  $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
  if (-not (Test-Path $vswhere)) {
    throw "cl.exe not in PATH and vswhere.exe not found. Install Visual Studio 2022 (Desktop development with C++)."
  }
  $vsPath = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
  if (-not $vsPath) {
    throw "Visual Studio C++ x64 toolset not found. Install 'Desktop development with C++' in Visual Studio Installer."
  }
  $vcvars = Join-Path $vsPath "VC\Auxiliary\Build\vcvars64.bat"
  if (-not (Test-Path $vcvars)) {
    throw "vcvars64.bat not found at $vcvars"
  }
  Write-Host "Loading MSVC x64 environment from $vcvars..."
  $dump = cmd /c "`"$vcvars`" >nul 2>&1 && set"
  if ($LASTEXITCODE -ne 0) {
    throw "Failed to initialize MSVC environment via $vcvars"
  }
  foreach ($line in $dump) {
    $idx = $line.IndexOf("=")
    if ($idx -gt 0) {
      $name = $line.Substring(0, $idx)
      $val = $line.Substring($idx + 1)
      Set-Item -Path "Env:$name" -Value $val
    }
  }
  if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
    throw "cl.exe still not found after loading $vcvars"
  }
}

function Resolve-CudaHome([string]$Explicit) {
  if ($Explicit) { return $Explicit }
  if ($env:CUDA_HOME) { return $env:CUDA_HOME }
  if ($env:CUDA_PATH) { return $env:CUDA_PATH }
  $base = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA"
  $v134 = Join-Path $base "v13.4"
  if (Test-Path $v134) { return $v134 }
  if (Test-Path $base) {
    $cand = Get-ChildItem -Path $base -Directory -Filter "v13.*" | Sort-Object Name -Descending | Select-Object -First 1
    if ($cand) { return $cand.FullName }
  }
  throw "CUDA Toolkit 13.x not found. Install CUDA Toolkit 13.4 or pass -CudaHome."
}

$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$Python = Join-Path $Root ".venv\Scripts\python.exe"
$AssetPython = Join-Path $Root ".venv-assets\Scripts\python.exe"
if (-not (Test-Path $Python)) { throw "Missing $Python; run scripts\install_sero_windows.ps1 first." }
if (-not (Test-Path $AssetPython)) { throw "Missing $AssetPython; run scripts\install_sero_windows.ps1 first." }

$defaultPaths = & $Python (Join-Path $Root "scripts\run.py") paths
if ($LASTEXITCODE -ne 0 -or $defaultPaths.Count -lt 3) {
  throw "Failed to resolve default paths from scripts/run.py"
}
if (-not $Weights) { $Weights = $defaultPaths[0] }
if (-not $Assets)  { $Assets  = $defaultPaths[1] }
if (-not $Build)   { $Build   = $defaultPaths[2] }

$Weights = [System.IO.Path]::GetFullPath($Weights)
$Assets  = [System.IO.Path]::GetFullPath($Assets)
$Build   = [System.IO.Path]::GetFullPath($Build)

if (-not (Test-Path (Join-Path $Weights "model.safetensors.index.json"))) {
  throw "No checkpoint at $Weights (missing model.safetensors.index.json). Pass -Weights or run scripts\install_sero_windows.ps1."
}

Import-MsvcEnv
$CudaHome = Resolve-CudaHome $CudaHome
$Nvcc = Join-Path $CudaHome "bin\nvcc.exe"
if (-not (Test-Path $Nvcc)) { throw "nvcc.exe not found at $Nvcc" }
$nvccVer = (& $Nvcc --version | Out-String)
Write-Host ($nvccVer.Trim())
if ($nvccVer -notmatch "release 13\.") {
  throw "CUDA 13.x (13.4 recommended) is required for Blackwell sm_120a; found: $nvccVer"
}

if (-not (Get-Command cmake.exe -ErrorAction SilentlyContinue)) {
  throw "cmake.exe not found in PATH. Install CMake 3.24+ or Visual Studio CMake tools."
}

$UseNinja = $false
if (-not $Generator) {
  if (Get-Command ninja.exe -ErrorAction SilentlyContinue) {
    $Generator = "Ninja"
    $UseNinja = $true
  } else {
    $Generator = "Visual Studio 17 2022"
  }
} elseif ($Generator -eq "Ninja") {
  $UseNinja = $true
}
Write-Host "CMake generator: $Generator | Jobs: $Jobs | Build: $Build"

$Deps = Join-Path $Build "deps"
$Comp = Join-Path $Build "components"
$Dist = Join-Path $Build "dist"
New-Item -ItemType Directory -Force -Path $Deps, $Comp, $Dist | Out-Null

# 1. Pinned TileLang headers (components/attn only includes header files from the wheel zip).
Write-Step "pinned dependencies (tilelang headers)"
$pinInfo = & $Python -c "import json,sys; d=json.load(open(sys.argv[1]))['dependencies']['tilelang']; print(d['version']); print(d['sha256'])" (Join-Path $Root "sources.lock.json")
$tlVer = $pinInfo[0].Trim()
$tlSha = $pinInfo[1].Trim().ToLowerInvariant()
$tlWhl = Get-ChildItem -Path $Deps -Filter "tilelang-$tlVer-*.whl" -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $tlWhl) {
  Invoke-Checked $Python @(
    "-m", "pip", "download", "--quiet", "--no-deps", "--only-binary=:all:",
    "--python-version", "3.12",
    "--platform", "manylinux_2_28_x86_64", "--platform", "manylinux_2_27_x86_64",
    "tilelang==$tlVer", "-d", $Deps
  )
  $tlWhl = Get-ChildItem -Path $Deps -Filter "tilelang-$tlVer-*.whl" | Select-Object -First 1
}
$actualSha = (Get-FileHash -Algorithm SHA256 -Path $tlWhl.FullName).Hash.ToLowerInvariant()
if ($actualSha -ne $tlSha) {
  throw "tilelang wheel SHA-256 mismatch: expected $tlSha, got $actualSha"
}
$TileLangDir = Join-Path $Deps "tilelang"
if (-not (Test-Path (Join-Path $TileLangDir "src\tl_templates"))) {
  $tmpDir = Join-Path $Deps "_tl_tmp"
  if (Test-Path $tmpDir) { Remove-Item -Recurse -Force $tmpDir }
  New-Item -ItemType Directory -Force -Path $tmpDir | Out-Null
  Invoke-Checked $Python @("-m", "zipfile", "-e", $tlWhl.FullName, $tmpDir)
  if (Test-Path $TileLangDir) { Remove-Item -Recurse -Force $TileLangDir }
  Move-Item -Path (Join-Path $tmpDir "tilelang") -Destination $TileLangDir
  Remove-Item -Recurse -Force $tmpDir
}

function Invoke-CmakeBuild([string]$Src, [string]$Bin, [string[]]$ExtraArgs, [bool]$DoInstall, [bool]$UsesCuda = $true) {
  $cfgArgs = @("-S", $Src, "-B", $Bin, "-G", $Generator)
  if (-not $UseNinja) {
    $cfgArgs += @("-A", "x64")
    if ($UsesCuda) {
      $cfgArgs += @("-T", "cuda=$CudaHome")
    }
  } else {
    $cfgArgs += "-DCMAKE_BUILD_TYPE=Release"
    if ($UsesCuda) {
      $cfgArgs += "-DCMAKE_CUDA_COMPILER=$($Nvcc -replace '\\','/')"
    }
  }
  $cfgArgs += $ExtraArgs
  Invoke-Checked cmake $cfgArgs
  $buildArgs = @("--build", $Bin, "--config", "Release", "--parallel", "$Jobs")
  Invoke-Checked cmake $buildArgs
  if ($DoInstall) {
    Invoke-Checked cmake @("--install", $Bin, "--config", "Release")
  }
}

# 2. Build and install all 6 components into $Comp (lib/, bin/, include/).
$CompSlash = $Comp -replace '\\','/'
$TileLangSlash = $TileLangDir -replace '\\','/'
foreach ($c in @("moe", "dense", "spark-policy", "fuse-head", "exl3", "attn")) {
  Write-Step "component $c"
  $extra = @("-DCMAKE_INSTALL_PREFIX=$CompSlash")
  if ($c -eq "attn") {
    $extra += "-DDS41_TILELANG_DIR=$TileLangSlash"
  }
  $usesCuda = ($c -ne "spark-policy")
  Invoke-CmakeBuild (Join-Path $Root "components\$c") (Join-Path $Build $c) $extra $true $usesCuda
}

# 3. Engine assets bound to the built ds41_engram.dll.
$EngramDll = Join-Path $Comp "bin\ds41_engram.dll"
if (-not (Test-Path $EngramDll)) { throw "Missing built Engram DLL at $EngramDll" }
Write-Step "engine assets $Assets"
Invoke-Checked $AssetPython @(
  (Join-Path $Root "scripts\prepare_assets.py"),
  "--weights", $Weights,
  "--out", $Assets,
  "--engram-library", $EngramDll
)

# 4. Engine build + CPU/protocol ctest suite.
Write-Step "engine"
$AuxFile = (Join-Path $Assets "auxiliary.json") -replace '\\','/'
$EngineBuild = Join-Path $Build "engine"
Invoke-CmakeBuild (Join-Path $Root "engine") $EngineBuild @(
  "-DDS41_COMPONENT_DIR=$CompSlash",
  "-DDS41_AUXILIARY_FILE=$AuxFile",
  "-DDS41_MOE_SOURCE_API=4",
  "-DDS41_SPARK_NATIVE=ON",
  "-DDS41_SPARK_POLICY_V2=ON"
) $false

Write-Step "engine tests (ctest)"
$env:PATH = "$Comp\bin;$CudaHome\bin;$CudaHome\bin\x64;$env:PATH"
Invoke-Checked ctest @("--test-dir", $EngineBuild, "-C", "Release", "--output-on-failure")

# 5. Assemble runtime directory build\dist.
Write-Step "runtime directory $Dist"
if (Test-Path $Dist) { Remove-Item -Recurse -Force $Dist }
New-Item -ItemType Directory -Force -Path $Dist | Out-Null

$EngineOut = if (Test-Path (Join-Path $EngineBuild "Release\ds41d.exe")) {
  Join-Path $EngineBuild "Release"
} else {
  $EngineBuild
}

foreach ($f in @("ds41d.exe", "engine_ops.dll", "ds41_spark.dll")) {
  $srcFile = Join-Path $EngineOut $f
  if (-not (Test-Path $srcFile)) { throw "Missing build artifact: $srcFile" }
  Copy-Item -Path $srcFile -Destination $Dist -Force
}
Copy-Item -Path (Join-Path $Comp "bin\*.dll") -Destination $Dist -Force

@'
import hashlib, json, sys
from pathlib import Path
dist = Path(sys.argv[1])
files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
         for p in sorted(dist.iterdir()) if p.is_file() and p.name != 'manifest.json'}
(dist / 'manifest.json').write_text(json.dumps({'files': files}, indent=1) + '\n', encoding='utf-8', newline='\n')
print(f'{len(files)} files in {dist}')
'@ | & $Python - $Dist
if ($LASTEXITCODE -ne 0) { throw "Failed writing manifest.json" }

Write-Host "`nBuilt native Windows ds41d runtime in $Dist" -ForegroundColor Green
