#!/bin/bash
# ============================================================
# SmolLM3-3B-Base benchmarking — environment setup
# Target pod: NVIDIA A40 (48 GB), RunPod, CUDA 12.8 driver
# ============================================================
set -e

export HF_HOME=/workspace/hf_cache
export HF_HUB_CACHE=/workspace/hf_cache/hub
export HF_ALLOW_CODE_EVAL=1
mkdir -p /workspace/hf_cache /workspace/results

echo "=== torch first (verify GPU visible before anything else) ==="
pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cu128
python -c "import torch; assert torch.cuda.is_available(), 'GPU NOT VISIBLE'; print('torch', torch.__version__, 'avail', torch.cuda.is_available())"

echo "=== vLLM + transformers (pinned) ==="
pip install vllm==0.9.1 transformers==4.53.2

echo "=== lm-evaluation-harness ==="
cd /workspace
git clone https://github.com/EleutherAI/lm-evaluation-harness.git 2>/dev/null || true
cd lm-evaluation-harness && pip install -e ".[math,vllm]" && cd ..

echo "=== Verify ==="
python -c "import torch; print('torch', torch.__version__, 'avail', torch.cuda.is_available())"
python -c "import vllm; print('vllm', vllm.__version__)"
python -c "import transformers; print('transformers', transformers.__version__)"

echo ""
echo "Ready. SmolLM3-3B-Base runs cleanly on the standard recipe (no special handling)."
echo "GPU-recovery if a run dies and the card is held:"
echo "  pkill -9 -f vllm; fuser -k /dev/nvidia*; sleep 8; nvidia-smi"
