#!/usr/bin/env bash
set -euo pipefail

export HF_HOME=/workspace/hf_cache
export HF_HUB_ENABLE_HF_TRANSFER=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p /workspace/hf_cache /workspace/models /workspace/results /workspace/code

echo "=== [1/4] System Info ==="
nvidia-smi
free -h
df -h / /workspace

echo "=== [2/4] Install latest transformers (Qwen4 support) & dependencies ==="
pip install --break-system-packages -q --no-cache-dir \
  "git+https://github.com/huggingface/transformers.git" \
  accelerate safetensors huggingface_hub hf_transfer hf-xet tiktoken sentencepiece einops protobuf

python3 -c "import torch, transformers; from transformers import Qwen4MoeForConditionalGeneration; print('PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available(), 'Transformers:', transformers.__version__)"

echo "=== [3/4] Download Qwen/Qwen4-35B-A3B & abliterated-patch-all ==="
python3 - <<'PY'
from huggingface_hub import snapshot_download
import time

t0 = time.time()
print("Downloading Qwen/Qwen4-35B-A3B ...", flush=True)
snapshot_download(
    repo_id="Qwen/Qwen4-35B-A3B",
    local_dir="/workspace/models/Qwen4-35B-A3B",
    max_workers=16,
)
print(f"Base model downloaded in {time.time()-t0:.1f}s", flush=True)

t1 = time.time()
print("Downloading huihui-ai/Huihui-Qwen4-35B-A3B-abliterated (abliterated-patch-all/*) ...", flush=True)
snapshot_download(
    repo_id="huihui-ai/Huihui-Qwen4-35B-A3B-abliterated",
    local_dir="/workspace/models/huihui-patch",
    allow_patterns=["abliterated-patch-all/*"],
    max_workers=8,
)
print(f"Patch downloaded in {time.time()-t1:.1f}s", flush=True)
PY

echo "=== [4/4] Run Full DF-Retain & DF-Retrain Experiment Pipeline ==="
cd /workspace/code
python3 -u scripts/run_full_experiment.py \
  --model-dir /workspace/models/Qwen4-35B-A3B \
  --patch-dir /workspace/models/huihui-patch/abliterated-patch-all \
  --out-dir /workspace/results \
  --stages "${STAGES:-0,1,2,3,4}" \
  --retrain-steps "${RETRAIN_STEPS:-60}" \
  --grad-accum "${GRAD_ACCUM:-4}" \
  --max-seq-len "${MAX_SEQ_LEN:-512}" \
  --lr "${LR:-3e-4}"
