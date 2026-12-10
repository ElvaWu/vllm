#!/usr/bin/env bash
# Usage: results/sweep/serve.sh <bf16|fp8|awq|w8a8>
# Server config for the concurrency sweep. run_sweep.py launches this script;
# run it by hand only for debugging. Quantized checkpoints default to
# models/Qwen3-8B-AWQ and models/Qwen3-8B-W8A8 (override with AWQ_MODEL /
# W8A8_MODEL).
set -euo pipefail
cd "$(dirname "$0")/../.."

variant=${1:?variant required: bf16|fp8|awq|w8a8}
case "$variant" in
  bf16) model=models/Qwen/; extra=(--dtype bfloat16) ;;
  fp8)  model=models/Qwen/; extra=(--dtype bfloat16 --quantization fp8) ;;
  awq)  model=${AWQ_MODEL:-models/Qwen3-8B-AWQ}; extra=() ;;
  w8a8) model=${W8A8_MODEL:-models/Qwen3-8B-W8A8}; extra=() ;;
  *) echo "unknown variant: $variant" >&2; exit 2 ;;
esac
[[ -f "$model/config.json" ]] || { echo "missing model: $model" >&2; exit 2; }

# Same as the baseline except:
#   --max-num-seqs 128            covers the highest sweep concurrency
#   --cudagraph-metrics           logs per-step padded token counts, which
#                                 run_sweep.py joins against the SM86 plan to
#                                 report the Triton hit rate
#   no --gpu-memory-utilization   KV cache is sized after warmup: ~43K tokens
#                                 for bf16 (85K for fp8), so concurrency 128
#                                 x 384 tokens preempts on bf16
# FlashInfer's sampling JIT build fails on this host; the baseline fell back
# to the same non-FlashInfer sampler implicitly (ninja was not on PATH).
export VLLM_USE_FLASHINFER_SAMPLER=0
exec .venv/bin/vllm serve "$model" \
  --served-model-name qwen3-8B \
  "${extra[@]}" \
  --max-model-len 2048 \
  --max-num-seqs 128 \
  --max-num-batched-tokens 2048 \
  --generation-config vllm \
  --cudagraph-metrics \
  --no-enable-prefix-caching
