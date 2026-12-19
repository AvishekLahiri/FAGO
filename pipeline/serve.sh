#!/bin/bash
# Serve the base model ("base") and the FAGO LoRA adapter ("fago") from one vLLM server.
# Usage: serve.sh ADAPTER_DIR [PORT]
exec vllm serve Qwen/Qwen3.8-27B-FP8 --revision c3a462cc3d38cf351f3b26cbd763469eeb74ef81 --port "${2:-8011}" \
  --served-model-name base --gpu-memory-utilization 0.92 --limit-mm-per-prompt '{"image":1,"video":0}' \
  --max-model-len 16000 --max-num-seqs 32 --reasoning-parser qwen3 \
  --enable-lora --max-loras 1 --max-lora-rank 16 --lora-modules "fago=$(realpath "$1")"
