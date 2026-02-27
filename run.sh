#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$SCRIPT_DIR}"
RESULTS_DIR="$PROJECT_DIR/results"
TRACES_DIR="$RESULTS_DIR/traces"
JOBS_DIR="$RESULTS_DIR/harbor_jobs"
TIMESTAMP="$(date +%Y-%m-%d__%H-%M-%S)"

N_CONCURRENT=2
MAX_TASKS=""
DRY_RUN=false
VLLM_BASE_URL="${VLLM_BASE_URL:-http://localhost:8000/v1}"
MODEL_NAME="${QWEN_MODEL_NAME:-Qwen3.5-27B}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --n-concurrent) N_CONCURRENT="$2"; shift 2 ;;
        --max-tasks) MAX_TASKS="$2"; shift 2 ;;
        --dry-run) DRY_RUN=true; shift ;;
        --model) MODEL_NAME="$2"; shift 2 ;;
        --vllm-url) VLLM_BASE_URL="$2"; shift 2 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

echo "============================================"
echo "TerminalBench 2.0 Evaluation"
echo "============================================"
echo "Timestamp:   $TIMESTAMP"
echo "Model:       $MODEL_NAME"
echo "vLLM URL:    $VLLM_BASE_URL"
echo "Concurrency: $N_CONCURRENT"
echo "Max tasks:   ${MAX_TASKS:-all}"
echo "Results:     $RESULTS_DIR"
echo "============================================"

echo ""
echo "Running pre-flight checks..."

if ! docker info >/dev/null 2>&1; then
    echo "[ERROR] Docker is not running."
    exit 1
fi
echo "[OK] Docker is running"

if curl -s "$VLLM_BASE_URL/models" >/dev/null 2>&1; then
    echo "[OK] vLLM server is responding"
else
    echo "[ERROR] vLLM server is not responding at $VLLM_BASE_URL"
    echo "Start it with: bash $PROJECT_DIR/start_server.sh"
    exit 1
fi

if command -v harbor >/dev/null 2>&1; then
    echo "[OK] Harbor is installed"
else
    echo "[ERROR] Harbor not found. Run: bash setup.sh"
    exit 1
fi

export VLLM_BASE_URL="$VLLM_BASE_URL"
export QWEN_MODEL_NAME="$MODEL_NAME"
export RESULTS_DIR="$TRACES_DIR"
export PYTHONPATH="$PROJECT_DIR:${PYTHONPATH:-}"

MAX_TASKS_JSON="null"
if [ -n "$MAX_TASKS" ]; then
    MAX_TASKS_JSON="$MAX_TASKS"
fi

RUN_DIR="$JOBS_DIR/$TIMESTAMP"
mkdir -p "$RUN_DIR" "$TRACES_DIR"

cat > "$RUN_DIR/run_config.json" << EOF
{
  "timestamp": "$TIMESTAMP",
  "model": "$MODEL_NAME",
  "vllm_url": "$VLLM_BASE_URL",
  "n_concurrent": $N_CONCURRENT,
  "max_tasks": $MAX_TASKS_JSON,
  "project_dir": "$PROJECT_DIR"
}
EOF

HARBOR_CMD=(
    harbor run
    --dataset terminal-bench@2.0
    --agent-import-path qwen_trace_agent:QwenTraceAgent
    --model "$MODEL_NAME"
    --n-concurrent "$N_CONCURRENT"
    --jobs-dir "$RUN_DIR"
)

if [ -n "$MAX_TASKS" ]; then
    HARBOR_CMD+=(--max-tasks "$MAX_TASKS")
fi

if [ "$DRY_RUN" = true ]; then
    echo "[DRY RUN] Command:"
    printf ' %q' "${HARBOR_CMD[@]}"
    echo ""
    exit 0
fi

echo ""
echo "Starting Harbor evaluation..."
cd "$PROJECT_DIR"
"${HARBOR_CMD[@]}" 2>&1 | tee "$RUN_DIR/run.log"

echo ""
echo "Post-processing Harbor outputs..."
python3 "$PROJECT_DIR/post_process.py" \
    --harbor-jobs-dir "$RUN_DIR" \
    --traces-dir "$TRACES_DIR" \
    2>&1 || echo "[WARN] Post-processing skipped"

echo ""
echo "Running analysis..."
python3 "$PROJECT_DIR/analyze_traces.py" \
    --traces-dir "$TRACES_DIR" \
    --output-dir "$RESULTS_DIR/summary" \
    --model-name "$MODEL_NAME"

if [ -f "$RESULTS_DIR/summary/failure_distribution.json" ]; then
    python3 "$PROJECT_DIR/compare_with_sota.py" \
        --qwen-dist "$RESULTS_DIR/summary/failure_distribution.json" \
        --output "$RESULTS_DIR/summary/cross_family_comparison.md"
fi

echo ""
echo "============================================"
echo "Evaluation complete"
echo "============================================"
echo "Traces:     $TRACES_DIR"
echo "Analysis:   $RESULTS_DIR/summary/failure_analysis_report.md"
echo "Comparison: $RESULTS_DIR/summary/cross_family_comparison.md"
echo "Harbor log: $RUN_DIR/run.log"
