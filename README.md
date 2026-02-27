# TerminalBench 2.0 Failure Trace Framework

This project evaluates a local Qwen model on `terminal-bench@2.0` (Harbor) and saves:

- full terminal traces
- task pass/fail from Harbor verifier
- failure mode category and failure reason (error message, stderr snippet, failed command)
- summary reports and cross-family comparison tables

## Resource Paths

Expected server paths:

- Dataset root: `/home/yuanqi_yao/dataset`
- Model root: `/home/yuanqi_yao/yyq/models`
- Project: `/home/yuanqi_yao/agentic/agentic/projects/trace`

This repo assumes model and dataset are already downloaded.

## Repository Layout

Current layout is flat (single directory):

- `qwen_trace_agent.py`
- `trace_logger.py`
- `failure_classifier.py`
- `taxonomy.py`
- `post_process.py`
- `analyze_traces.py`
- `compare_with_sota.py`
- `start_server.sh`
- `setup.sh`
- `run.sh`

## Quick Start

```bash
cd /home/yuanqi_yao/agentic/agentic/projects/trace
bash setup.sh
bash start_server.sh
bash run.sh --n-concurrent 2
```

Optional:

```bash
bash run.sh --max-tasks 10
bash run.sh --model Qwen3.5-27B
```

## Model Name Note

Scripts use local folder name, not HuggingFace repo ID.

- default model folder name: `Qwen3.5-27B`
- if your folder name is different, set:
  - `QWEN_MODEL_NAME=<folder_name>` or
  - `QWEN_MODEL_PATH=/absolute/path/to/model`

## Output Retention

All outputs are stored under `results/`:

- `results/traces/*.json`: raw task traces
- `results/traces/*_atif.json`: ATIF-compatible traces
- `results/harbor_jobs/<timestamp>/run.log`: Harbor run log
- `results/harbor_jobs/<timestamp>/run_config.json`: run config snapshot
- `results/summary/failure_analysis_report.md`: detailed report
- `results/summary/failure_distribution.json`: aggregate metrics
- `results/summary/cross_family_comparison.md`: Qwen vs GPT/Claude view

## Failure Reason Fields

Each trace includes:

- `failure_classification.category`
- `failure_classification.subtype`
- `failure_classification.error_message`
- `failure_classification.stderr_snippet`
- `failure_classification.command_that_failed`
- `failure_classification.first_error_turn`
