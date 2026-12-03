#!/usr/bin/env bash
# Plug-and-play setup for ds41d-s0ma (0xSero 2.7 bpw EXL3 on RTX PRO 6000 Blackwell + 128 GB RAM).
#
# Usage:
#   scripts/install_sero.sh [options]
#
# Options:
#   --sero-dir PATH      Use an already-downloaded 0xSero/DeepSeek-V4.1-Flash-1017-EXL3-2.7bpw directory
#                        (or its Hugging Face cache folder). When --weights is omitted, runs in standalone
#                        Sero mode with ZERO download of the 510 GB official checkpoint (only fetches the
#                        2 missing Engram shards if not already inside --sero-dir).
#   --weights PATH       Override checkpoint directory (official deepseek-ai/DeepSeek-V4.1-Flash-1017 or
#                        standalone 0xSero dir). If neither --sero-dir nor --weights is passed, defaults to
#                        standalone 0xSero (~402 GB total incl. Engram shards, vs ~700 GB with official).
#   --bank PATH          Output directory for the packed Sero bank (default: models/sero-bank).
#   --max-context N      Context window in tokens (default: 262144; use 1048576 for 1M).
#   --vram-reserve GIB   Reserve GiB of VRAM for another local GPU process (optional).
#   --mtp-k2             Also quantize the 3-layer DSpark drafter to EXL3 K2 (~5 min, +speed).
#   --no-start           Finish build/setup without starting the systemd user service.
#   -h, --help           Show this help.
#
# Every step is resumable: re-running skips already-completed downloads, banks, and environments.
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.4}"
SERO_DIR=""
WEIGHTS=""
WEIGHTS_EXPLICIT=0
BANK="$ROOT/models/sero-bank"
MAX_CTX="262144"
VRAM_RESERVE=""
BUILD_MTP_K2=0
START_SERVICE=1

while (( $# )); do
  case "$1" in
    --sero-dir)     SERO_DIR="$2"; shift 2;;
    --weights)      WEIGHTS="$2"; WEIGHTS_EXPLICIT=1; shift 2;;
    --bank)         BANK="$2"; shift 2;;
    --max-context)  MAX_CTX="$2"; shift 2;;
    --vram-reserve) VRAM_RESERVE="$2"; shift 2;;
    --mtp-k2)       BUILD_MTP_K2=1; shift;;
    --no-start)     START_SERVICE=0; shift;;
    -h|--help)      sed -n '2,21p' "$0"; exit 0;;
    *)              echo "install_sero.sh: unknown option $1" >&2; exit 2;;
  esac
done

step() { printf '\n========================================================================\n== %s\n========================================================================\n' "$*"; }
die()  { echo -e "ERROR: $*" >&2; exit 1; }

cuda_install_hint() {
  local dist="ubuntu2404"
  if [[ -r /etc/os-release ]]; then
    local ver; ver="$(. /etc/os-release && echo "${VERSION_ID:-24.04}" | tr -d '.')"
    [[ "$ver" == "2204" || "$ver" == "2404" ]] && dist="ubuntu${ver}"
  fi
  cat <<EOF
Add the NVIDIA CUDA APT repository first, then install CUDA 13.4.0 + build headers:
  wget -q https://developer.download.nvidia.com/compute/cuda/repos/${dist}/x86_64/cuda-keyring_1.1-1_all.deb
  sudo dpkg -i cuda-keyring_1.1-1_all.deb && rm -f cuda-keyring_1.1-1_all.deb
  sudo apt-get update
  sudo apt-get install -y build-essential cmake libssl-dev cuda-nvcc-13-4 cuda-cudart-dev-13-4 cuda-cccl-13-4 libcufile-dev-13-4
EOF
}

step "1/7 Preflight checks"
command -v nvidia-smi >/dev/null 2>&1 || die "nvidia-smi not found; install NVIDIA driver 615+."
GPU_INFO="$(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader | head -n 1)"
echo "GPU: $GPU_INFO"
DRV_MAJOR="$(echo "$GPU_INFO" | awk -F',' '{gsub(/ /,"",$2); split($2,a,"."); print a[1]}')"
if [[ -n "$DRV_MAJOR" ]] && (( DRV_MAJOR < 595 )); then
  echo "WARNING: NVIDIA driver $DRV_MAJOR detected (< R595 / R615). CUDA 13.4 requires driver R615+ (or cuda-compat-13-4 on Data Center GPUs)." >&2
fi

NVCC="$CUDA_HOME/bin/nvcc"
[[ -x "$NVCC" ]] || die "CUDA 13.4 nvcc not found at $NVCC (or set CUDA_HOME).\n\n$(cuda_install_hint)"
"$NVCC" --version | grep -q "release 13.4," || die "$NVCC is not CUDA 13.4.0 (ds41d pins libcudart.so.13.4.92)."
CUDART="$(realpath "$CUDA_HOME/targets/x86_64-linux/lib/libcudart.so.13" 2>/dev/null || true)"
[[ -n "$CUDART" ]] || die "libcudart.so.13 not found under $CUDA_HOME."
echo "7fb00519a24512bf677b59e87921e5c05aac8246ceb6a57435c0d9dfeef364f6  $CUDART" | sha256sum -c --quiet - \
  || die "$CUDART is not CUDA 13.4.0's libcudart.so.13.4.92."

MISSING_PKGS=()
command -v cmake >/dev/null 2>&1 || MISSING_PKGS+=(cmake)
command -v g++   >/dev/null 2>&1 || MISSING_PKGS+=(build-essential)
[[ -f /usr/include/openssl/evp.h ]] || MISSING_PKGS+=(libssl-dev)
[[ -f "$CUDA_HOME/include/cufile.h" ]] || MISSING_PKGS+=(libcufile-dev-13-4)
if [[ ! -f "$CUDA_HOME/include/cccl/cub/block/block_scan.cuh" && ! -f "$CUDA_HOME/include/cub/block/block_scan.cuh" ]]; then
  MISSING_PKGS+=(cuda-cccl-13-4)
fi
if (( ${#MISSING_PKGS[@]} )); then
  die "Missing build packages: ${MISSING_PKGS[*]}.\n\n$(cuda_install_hint)"
fi

if ! command -v uv >/dev/null 2>&1 && ! command -v python3.12 >/dev/null 2>&1; then
  die "Need uv (https://docs.astral.sh/uv/) or python3.12 installed."
fi

resolve_sero_dir() {
  local p="$1"
  p="$(realpath "$p")"
  if [[ -f "$p/exl3_moe_plan.json" ]]; then
    echo "$p"
    return 0
  fi
  if [[ -d "$p/snapshots" ]]; then
    local snap
    for snap in "$p"/snapshots/*; do
      if [[ -f "$snap/exl3_moe_plan.json" ]]; then
        realpath "$snap"
        return 0
      fi
    done
  fi
  die "--sero-dir does not contain exl3_moe_plan.json (and no snapshots/*/exl3_moe_plan.json): $p"
}

if [[ -n "$SERO_DIR" ]]; then
  [[ -d "$SERO_DIR" ]] || die "--sero-dir directory does not exist: $SERO_DIR"
  SERO_DIR="$(resolve_sero_dir "$SERO_DIR")"
  echo "Using local 0xSero quant directory: $SERO_DIR"
fi

STANDALONE_SERO=0
if (( WEIGHTS_EXPLICIT )); then
  WEIGHTS="$(realpath -m "$WEIGHTS")"
  if [[ -f "$WEIGHTS/exl3_moe_plan.json" ]]; then
    STANDALONE_SERO=1
    [[ -n "$SERO_DIR" ]] || SERO_DIR="$WEIGHTS"
  fi
elif [[ -n "$SERO_DIR" ]]; then
  WEIGHTS="$SERO_DIR"
  STANDALONE_SERO=1
elif [[ -f "$ROOT/models/DeepSeek-V4.1-Flash-1017/model.safetensors.index.json" ]]; then
  WEIGHTS="$(realpath -m "$ROOT/models/DeepSeek-V4.1-Flash-1017")"
  STANDALONE_SERO=0
else
  SERO_DIR="$(realpath -m "$ROOT/models/DeepSeek-V4.1-Flash-1017-EXL3-2.7bpw")"
  WEIGHTS="$SERO_DIR"
  STANDALONE_SERO=1
fi

BANK="$(realpath -m "$BANK")"
RAM_GIB="$(awk '/MemTotal:/ {printf "%d", $2/1048576}' /proc/meminfo)"
MODE_LABEL="standalone 0xSero (no 510 GB official checkpoint needed)"
(( STANDALONE_SERO )) || MODE_LABEL="official weights + Sero bank"
echo "System RAM: ${RAM_GIB} GiB | Mode: $MODE_LABEL"
echo "Weights: $WEIGHTS | Sero bank: $BANK"
(( RAM_GIB >= 112 )) || echo "WARNING: ${RAM_GIB} GiB RAM detected; 128 GiB+ is recommended so the full Sero bank fits in VRAM + RAM." >&2

step "2/7 Python environments (scripts/setup.sh)"
"$ROOT/scripts/setup.sh"

step "3/7 Configure config.local.json"
python3 - "$ROOT/config.local.json" "$WEIGHTS" "$BANK" "$MAX_CTX" "$VRAM_RESERVE" <<'PY'
import json, sys
from pathlib import Path

cfg_path = Path(sys.argv[1])
weights, bank, max_ctx, vram_res = sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
cfg["weights"] = weights
cfg["experts"] = "sero"
cfg["sero_bank"] = bank
cfg["max_context"] = max_ctx
if vram_res:
    cfg["vram_reserve_gib"] = vram_res
cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")
print(f"Wrote {cfg_path}:\n{cfg_path.read_text().strip()}")
PY

if (( STANDALONE_SERO )); then
  step "4/7 Standalone 0xSero checkpoint & Engram shards (skipping 510 GB official download)"
  "$ROOT/.venv/bin/python" - "$WEIGHTS" "$ROOT/scripts/assets/hf-lfs.json" <<'PY'
import json, sys
from pathlib import Path

dest = Path(sys.argv[1])
lock = json.loads(Path(sys.argv[2]).read_text())
engram_files = {f["path"]: f["size"] for f in lock["files"]
                if f["path"] in ("model-00047-of-00048.safetensors", "model-00048-of-00048.safetensors")}

if not (dest / "exl3_moe_plan.json").is_file() or not (dest / "model.safetensors.index.json").is_file():
    from huggingface_hub import snapshot_download
    dest.mkdir(parents=True, exist_ok=True)
    print(f"Downloading 0xSero/DeepSeek-V4.1-Flash-1017-EXL3-2.7bpw (~199 GB) into {dest}...", flush=True)
    snapshot_download("0xSero/DeepSeek-V4.1-Flash-1017-EXL3-2.7bpw", local_dir=dest, max_workers=8)

missing = [fn for fn, sz in sorted(engram_files.items())
           if not (dest / fn).is_file() or (dest / fn).stat().st_size != sz]
if not missing:
    print(f"Standalone 0xSero checkpoint + both Engram shards already present at {dest} (0 bytes to download).", flush=True)
else:
    from huggingface_hub import snapshot_download
    print(f"Fetching missing Engram shard(s) only ({', '.join(missing)}) from {lock['repo']} @ {lock['revision']}...", flush=True)
    snapshot_download(lock["repo"], revision=lock["revision"], local_dir=dest,
                      allow_patterns=missing, max_workers=8)
    still = [fn for fn, sz in sorted(engram_files.items())
             if not (dest / fn).is_file() or (dest / fn).stat().st_size != sz]
    if still:
        raise SystemExit(f"Engram shard download incomplete: {still}")
    print(f"Engram shards ready in {dest}.", flush=True)
PY
else
  step "4/7 Official DeepSeek-V4.1-Flash-1017 checkpoint (~510 GB, resumable)"
  if "$ROOT/.venv/bin/python" "$ROOT/scripts/download.py" --verify-only --weights "$WEIGHTS" >/dev/null 2>&1; then
    echo "Official checkpoint already verified at $WEIGHTS."
  else
    echo "Downloading / resuming official pinned checkpoint into $WEIGHTS..."
    "$ROOT/.venv/bin/python" "$ROOT/scripts/download.py" --weights "$WEIGHTS"
  fi
fi

step "5/7 Pack 0xSero 2.7 bpw EXL3 routed experts + dense tensors"
SRC_ARGS=()
if [[ -n "$SERO_DIR" ]]; then
  SRC_ARGS=(--source "$SERO_DIR")
fi
if [[ -f "$BANK/records-mixed.tsv" && -f "$BANK/receipts.json" && -f "$BANK/mixed-p80.placement" ]]; then
  echo "Routed expert bank already present at $BANK (run scripts/sero_bank.py verify $BANK to re-check)."
else
  "$ROOT/.venv/bin/python" "$ROOT/scripts/sero_bank.py" fetch "$BANK" "${SRC_ARGS[@]}"
fi
if [[ -f "$BANK/dense/dense.json" && -f "$BANK/dense/dense.bin" ]]; then
  echo "Dense EXL3 bank already present at $BANK/dense."
else
  "$ROOT/.venv/bin/python" "$ROOT/scripts/sero_bank.py" dense "$BANK/dense" "${SRC_ARGS[@]}"
fi

step "6/7 Build ds41d components, engine assets, and binary (scripts/build.sh)"
CUDA_HOME="$CUDA_HOME" "$ROOT/scripts/build.sh"

if (( BUILD_MTP_K2 )); then
  step "6b/7 Optional: Quantize DSpark drafter to EXL3 K2 (models/mtp-k2)"
  MTP_DIR="$ROOT/models/mtp-k2"
  if [[ -f "$MTP_DIR/records-mtp.tsv" && -f "$MTP_DIR/receipts.json" ]]; then
    echo "MTP K2 bank already present at $MTP_DIR."
  else
    EXL_VENV="$ROOT/.venv-exl3"
    if [[ ! -x "$EXL_VENV/bin/python" ]] || ! "$EXL_VENV/bin/python" -m pip --version >/dev/null 2>&1; then
      rm -rf "$EXL_VENV"
      if command -v uv >/dev/null 2>&1; then
        uv venv --seed --python 3.12 "$EXL_VENV"
      else
        python3.12 -m venv "$EXL_VENV"
      fi
      "$EXL_VENV/bin/pip" install --disable-pip-version-check torch --index-url https://download.pytorch.org/whl/cu130
      "$EXL_VENV/bin/pip" install --disable-pip-version-check exllamav3 safetensors numpy
    fi
    "$EXL_VENV/bin/python" "$ROOT/scripts/mtp_bank.py" quantize "$MTP_DIR" --weights "$WEIGHTS" --k 2
  fi
fi

if (( START_SERVICE )); then
  step "7/7 Start ds41d systemd user service"
  python3 "$ROOT/scripts/run.py" start
  echo ""
  echo "ds41d-s0ma is up at http://127.0.0.1:18087/v1 (model: deepseek-v4.1-flash-1017)"
  echo "Quick test:"
  echo "  curl -s http://127.0.0.1:18087/v1/chat/completions -H 'Content-Type: application/json' -d '{\"model\":\"deepseek-v4.1-flash-1017\",\"messages\":[{\"role\":\"user\",\"content\":\"Hi!\"}],\"max_tokens\":64}'"
  echo "Logs / stop:"
  echo "  python3 scripts/run.py logs"
  echo "  python3 scripts/run.py stop"
else
  step "7/7 Done (--no-start)"
  echo "Start anytime with: python3 scripts/run.py start"
fi
