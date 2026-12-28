#!/usr/bin/env bash
set -euo pipefail

REPO_ID="${HF_REPO:-Qwen/Qwen4-35B-A3B}"
OUT_DIR="${HOME}/models/Qwen4-35B"
REVISION=""
MAX_WORKERS=8
DRY_RUN=0

usage() {
    cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Download Qwen4-35B-A3B BF16 safetensors and tokenizer files from Hugging Face.

Options:
  --repo REPO_ID     Hugging Face repo ID (default: ${REPO_ID})
  --out DIR          Destination directory (default: ${OUT_DIR})
  --revision REV     Optional branch, tag, or commit hash
  --max-workers N    Parallel download workers (default: ${MAX_WORKERS})
  --dry-run          Show files that would be downloaded without downloading
  -h, --help         Show this help message

Environment:
  HF_TOKEN           Optional Hugging Face access token for gated/private repos
  HF_REPO            Default repository ID override
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --repo)
            [ $# -ge 2 ] || { echo "error: --repo requires a value" >&2; exit 2; }
            REPO_ID="$2"
            shift 2
            ;;
        --out)
            [ $# -ge 2 ] || { echo "error: --out requires a value" >&2; exit 2; }
            OUT_DIR="$2"
            shift 2
            ;;
        --revision)
            [ $# -ge 2 ] || { echo "error: --revision requires a value" >&2; exit 2; }
            REVISION="$2"
            shift 2
            ;;
        --max-workers)
            [ $# -ge 2 ] || { echo "error: --max-workers requires a value" >&2; exit 2; }
            MAX_WORKERS="$2"
            shift 2
            ;;
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "error: unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

case "$MAX_WORKERS" in
    ''|*[!0-9]*|0)
        echo "error: --max-workers must be a positive integer" >&2
        exit 2
        ;;
esac

mkdir -p "$OUT_DIR"

PATTERNS=(
    "*.safetensors"
    "model.safetensors.index.json"
    "config.json"
    "generation_config.json"
    "tiktoken.model"
    "tokenizer_config.json"
)

if command -v hf >/dev/null 2>&1; then
    cmd=(
        hf download "$REPO_ID"
        --local-dir "$OUT_DIR"
        --max-workers "$MAX_WORKERS"
    )
    for pat in "${PATTERNS[@]}"; do
        cmd+=(--include "$pat")
    done
    if [ -n "$REVISION" ]; then
        cmd+=(--revision "$REVISION")
    fi
    if [ "$DRY_RUN" -eq 1 ]; then
        cmd+=(--dry-run)
    fi
    echo "Downloading ${REPO_ID} -> ${OUT_DIR} via hf CLI..."
    "${cmd[@]}"
elif command -v python3 >/dev/null 2>&1 && python3 -c "import huggingface_hub" >/dev/null 2>&1; then
    if [ "$DRY_RUN" -eq 1 ]; then
        echo "error: --dry-run requires the 'hf' CLI" >&2
        exit 1
    fi
    echo "Downloading ${REPO_ID} -> ${OUT_DIR} via huggingface_hub..."
    python3 - "$REPO_ID" "$OUT_DIR" "$REVISION" "$MAX_WORKERS" "${PATTERNS[@]}" <<'PY'
import sys
from huggingface_hub import snapshot_download

repo_id, out_dir, revision, max_workers, *patterns = sys.argv[1:]
snapshot_download(
    repo_id=repo_id,
    local_dir=out_dir,
    revision=revision or None,
    allow_patterns=patterns,
    max_workers=int(max_workers),
)
PY
else
    echo "error: neither 'hf' CLI nor Python 'huggingface_hub' is installed." >&2
    echo "Install the Hugging Face CLI: curl -LsSf https://hf.co/cli/install.sh | bash -s" >&2
    echo "Or install the Python package: pip install -U huggingface_hub" >&2
    exit 1
fi

if [ "$DRY_RUN" -eq 0 ]; then
    echo
    echo "Download complete: ${OUT_DIR}"
    echo "Next, pack runtime weights:"
    echo "  python3 tools/pack_weights.py --pack-runtime-int8 --src \"${OUT_DIR}\" --out weights"
fi
