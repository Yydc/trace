#!/bin/bash
set -euo pipefail

MODEL_DIR="/home/yuanqi_yao/yyq/models"
MODEL_NAME="${QWEN_MODEL_NAME:-Qwen3.5-27B}"
MODEL_PATH="${QWEN_MODEL_PATH:-$MODEL_DIR/$MODEL_NAME}"
PORT="${VLLM_PORT:-8000}"
HOST="${VLLM_HOST:-0.0.0.0}"

# Auto-detect tensor parallelism based on available GPUs
NUM_GPUS=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | wc -l || echo "1")
TP=${TENSOR_PARALLEL:-$NUM_GPUS}

echo "============================================"
echo "Starting vLLM Server"
echo "============================================"
echo "Model:    $MODEL_PATH"
echo "GPUs:     $NUM_GPUS (tensor-parallel=$TP)"
echo "Port:     $PORT"
echo "============================================"

# Check if model exists
if [ ! -d "$MODEL_PATH" ]; then
    echo "[ERROR] Model not found at $MODEL_PATH"
    echo "Set QWEN_MODEL_NAME or QWEN_MODEL_PATH to the local model directory."
    exit 1
fi

# Check for quantized flag
EXTRA_ARGS=""
if [[ "${1:-}" == "--quantized" ]] || [[ "${QUANTIZED:-0}" == "1" ]]; then
    echo "Using quantized model settings..."
    EXTRA_ARGS="--quantization awq"
fi

# Set max model length (adjust based on your GPU memory)
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"

echo ""
echo "Starting vLLM server..."
echo "API will be available at: http://$HOST:$PORT/v1"
echo ""

python -m vllm.entrypoints.openai.api_server \
    --model "$MODEL_PATH" \
    --served-model-name "$MODEL_NAME" \
    --host "$HOST" \
    --port "$PORT" \
    --tensor-parallel-size "$TP" \
    --max-model-len "$MAX_MODEL_LEN" \
    --trust-remote-code \
    --enable-auto-tool-choice \
    --dtype auto \
    $EXTRA_ARGS \
    2>&1 | tee "$MODEL_DIR/vllm_server.log"
