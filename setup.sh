#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
DATASET_DIR="/home/yuanqi_yao/dataset"
MODEL_DIR="/home/yuanqi_yao/yyq/models"
PROJECT_DIR="/home/yuanqi_yao/agentic/agentic/projects/trace"
MODEL_NAME="${QWEN_MODEL_NAME:-Qwen3.5-27B}"
MODEL_PATH="$MODEL_DIR/$MODEL_NAME"

echo "============================================"
echo "TerminalBench 2.0 Trace Framework Setup"
echo "============================================"

echo ""
echo "[1/4] Creating project directories..."
mkdir -p "$PROJECT_DIR/results/traces"
mkdir -p "$PROJECT_DIR/results/summary"
mkdir -p "$PROJECT_DIR/results/harbor_jobs"
mkdir -p "$DATASET_DIR"
mkdir -p "$MODEL_DIR"

echo ""
echo "[2/4] Installing Harbor..."
if ! command -v harbor >/dev/null 2>&1; then
    pip install harbor >/dev/null 2>&1 || uv tool install harbor >/dev/null 2>&1 || {
        echo "[ERROR] Harbor install failed. Install manually and rerun."
        exit 1
    }
fi
echo "Harbor: $(harbor --version 2>/dev/null || echo "installed")"

echo ""
echo "[3/4] Installing Python dependencies..."
pip install openai vllm transformers accelerate \
    huggingface_hub datasets pandas matplotlib seaborn tabulate \
    --quiet 2>/dev/null || true

echo ""
echo "[4/4] Syncing project files..."
if [ "$SCRIPT_DIR" != "$PROJECT_DIR" ]; then
    mkdir -p "$PROJECT_DIR"
    for path in "$SCRIPT_DIR"/README.md "$SCRIPT_DIR"/*.py "$SCRIPT_DIR"/*.sh; do
        if [ -f "$path" ]; then
            cp -f "$path" "$PROJECT_DIR"/
        fi
    done
fi

echo ""
echo "Resource check:"
if [ -d "$MODEL_PATH" ]; then
    echo "  [OK] Model found: $MODEL_PATH"
else
    echo "  [WARN] Model path not found: $MODEL_PATH"
    echo "         Set QWEN_MODEL_NAME if your local folder name differs."
fi
if [ -d "$DATASET_DIR" ]; then
    echo "  [OK] Dataset root found: $DATASET_DIR"
else
    echo "  [WARN] Dataset root not found: $DATASET_DIR"
fi

echo ""
echo "============================================"
echo "Setup complete"
echo "============================================"
echo "Project: $PROJECT_DIR"
echo "Results: $PROJECT_DIR/results"
echo ""
echo "Next steps:"
echo "  1. Start vLLM:   bash $PROJECT_DIR/start_server.sh"
echo "  2. Run eval:     bash $PROJECT_DIR/run.sh"
echo "  3. Analyze:      python $PROJECT_DIR/analyze_traces.py"
