#!/usr/bin/env python3
"""
Standalone test: verify the agent + trace + classifier pipeline works
WITHOUT requiring Harbor. Uses a simple mock environment.

Usage:
    python test_standalone.py [--vllm-url URL] [--model MODEL]

This runs 5 fake tasks to verify:
1. LLM connection works
2. Traces are recorded correctly  
3. Failure classifier produces expected output
"""

import asyncio
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

try:
    from taxonomy import TaskTrace, TurnRecord, FailureClassification
    from failure_classifier import FailureClassifier
    from trace_logger import TraceLogger
except ImportError:
    from classifier.taxonomy import TaskTrace, TurnRecord, FailureClassification
    from classifier.failure_classifier import FailureClassifier
    from agent.trace_logger import TraceLogger


# Mock tasks for testing

MOCK_TASKS = [
    {
        "task_id": "test-cmd-not-found",
        "description": "Tests Command not found classification",
        "turns": [
            {"command": "rustup --version", "stdout": "", "stderr": "bash: rustup: command not found", "exit_code": 127},
            {"command": "cargo build", "stdout": "", "stderr": "bash: cargo: command not found", "exit_code": 127},
        ],
        "passed": False,
        "expected_category": "Invocation",
        "expected_subtype": "Command not found",
    },
    {
        "task_id": "test-segfault",
        "description": "Tests Segmentation fault classification",
        "turns": [
            {"command": "which gcc", "stdout": "/usr/bin/gcc", "stderr": "", "exit_code": 0},
            {"command": "gcc -o main main.c", "stdout": "", "stderr": "", "exit_code": 0},
            {"command": "./main", "stdout": "", "stderr": "Segmentation fault (core dumped)", "exit_code": 139},
        ],
        "passed": False,
        "expected_category": "Runtime",
        "expected_subtype": "Segmentation fault",
    },
    {
        "task_id": "test-module-not-found",
        "description": "Tests Module not found classification",
        "turns": [
            {"command": "python3 -c 'import flask'", "stdout": "",
             "stderr": "Traceback (most recent call last):\n  File \"<string>\", line 1, in <module>\nModuleNotFoundError: No module named 'flask'",
             "exit_code": 1},
            {"command": "pip install flask", "stdout": "Successfully installed flask", "stderr": "", "exit_code": 0},
            {"command": "python3 app.py", "stdout": "",
             "stderr": "Traceback (most recent call last):\n  File \"app.py\", line 5\n    def main(\nSyntaxError: unexpected EOF while parsing",
             "exit_code": 1},
        ],
        "passed": False,
        "expected_category": "REPL",
        "expected_subtype": "Script syntax errors",
    },
    {
        "task_id": "test-success",
        "description": "Tests successful task",
        "turns": [
            {"command": "echo 'hello world' > output.txt", "stdout": "", "stderr": "", "exit_code": 0},
            {"command": "cat output.txt", "stdout": "hello world", "stderr": "", "exit_code": 0},
        ],
        "passed": True,
        "expected_category": "None",
        "expected_subtype": "None",
    },
    {
        "task_id": "test-assert-error",
        "description": "Tests Assert error classification",
        "turns": [
            {"command": "python3 solution.py", "stdout": "Running...", "stderr": "", "exit_code": 0},
            {"command": "pytest test_solution.py", "stdout": "",
             "stderr": "FAILED test_solution.py::test_output - AssertionError: Expected 42 got 0",
             "exit_code": 1},
        ],
        "passed": False,
        "expected_category": "Testing",
        "expected_subtype": "Assert error",
    },
]


def test_classifier():
    """Test the failure classifier on mock data."""
    print("=" * 60)
    print("Testing Failure Classifier")
    print("=" * 60)

    results = []
    output_dir = Path("/tmp/trace_test")
    output_dir.mkdir(parents=True, exist_ok=True)

    for task in MOCK_TASKS:
        print(f"\n--- {task['task_id']}: {task['description']} ---")

        logger = TraceLogger(
            task_id=task["task_id"],
            model_name="test-model",
            output_dir=str(output_dir),
        )

        for turn_data in task["turns"]:
            logger.record_turn(
                llm_input_messages=[],
                llm_output="[mock response]",
                llm_reasoning="[mock reasoning]",
                command=turn_data["command"],
                stdout=turn_data["stdout"],
                stderr=turn_data["stderr"],
                exit_code=turn_data["exit_code"],
            )

        logger.set_result(passed=task["passed"])

        # Classify
        FailureClassifier.classify_and_annotate(logger.trace)
        logger.save()

        cls = logger.trace.failure_classification
        cat = cls.category.value if cls else "?"
        sub = cls.subtype.value if cls else "?"

        expected_cat = task["expected_category"]
        expected_sub = task["expected_subtype"]

        cat_match = "OK" if cat == expected_cat else "FAIL"
        sub_match = "OK" if sub == expected_sub else "FAIL"

        print(f"  Category:  {cat_match} {cat} (expected: {expected_cat})")
        print(f"  Subtype:   {sub_match} {sub} (expected: {expected_sub})")

        # Check stages
        for turn in logger.trace.turns:
            print(f"  Turn {turn.turn_id}: stage={turn.stage}, error={turn.error_type}")

        results.append({
            "task_id": task["task_id"],
            "category_match": cat == expected_cat,
            "subtype_match": sub == expected_sub,
        })

    # Summary
    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    total = len(results)
    cat_correct = sum(1 for r in results if r["category_match"])
    sub_correct = sum(1 for r in results if r["subtype_match"])
    print(f"Category accuracy: {cat_correct}/{total} ({cat_correct/total*100:.0f}%)")
    print(f"Subtype accuracy:  {sub_correct}/{total} ({sub_correct/total*100:.0f}%)")
    print(f"Trace files saved to: {output_dir}")

    return all(r["category_match"] and r["subtype_match"] for r in results)


async def test_vllm_connection():
    """Test connection to vLLM server."""
    print("\n" + "=" * 60)
    print("Testing vLLM Connection")
    print("=" * 60)

    try:
        from openai import AsyncOpenAI
        vllm_url = os.environ.get("VLLM_BASE_URL", "http://localhost:8000/v1")
        client = AsyncOpenAI(base_url=vllm_url, api_key="not-needed")

        # List models
        models = await client.models.list()
        print(f"  [OK] vLLM server responding at {vllm_url}")
        for m in models.data:
            print(f"    Model: {m.id}")

        # Quick completion test
        response = await client.chat.completions.create(
            model=models.data[0].id,
            messages=[{"role": "user", "content": "Say 'hello' and nothing else."}],
            max_tokens=10,
        )
        print(f"  [OK] Completion test: '{response.choices[0].message.content}'")
        print(f"    Tokens: {response.usage.prompt_tokens} in, {response.usage.completion_tokens} out")
        return True

    except Exception as e:
        print(f"  [FAIL] vLLM connection failed: {e}")
        print("    Start vLLM with: bash start_server.sh")
        return False


def test_analysis_pipeline():
    """Test the analysis pipeline on mock traces."""
    print("\n" + "=" * 60)
    print("Testing Analysis Pipeline")
    print("=" * 60)

    from analyze_traces import (
        load_traces, compute_failure_distribution,
        compute_cause_grouping, generate_full_report,
    )

    traces = load_traces("/tmp/trace_test")
    print(f"  Loaded {len(traces)} traces")

    dist = compute_failure_distribution(traces)
    print(f"  Pass rate: {dist['pass_rate']}%")
    print(f"  Categories: {dist['category_distribution']}")
    print(f"  Top subtypes: {dict(list(dist['subtype_distribution'].items())[:5])}")

    cause = compute_cause_grouping(dist['subtype_distribution'])
    print(f"  Cause groups: {cause}")

    report = generate_full_report(traces, "Test Model")
    report_path = "/tmp/trace_test/test_report.md"
    with open(report_path, "w") as f:
        f.write(report)
    print(f"  Report saved to {report_path}")
    print("  [OK] Analysis pipeline works!")
    return True


def main():
    print("TerminalBench Trace Framework - Standalone Test")
    print()

    # Test 1: Classifier
    classifier_ok = test_classifier()

    # Test 2: vLLM (optional)
    vllm_ok = asyncio.run(test_vllm_connection())

    # Test 3: Analysis pipeline
    analysis_ok = test_analysis_pipeline()

    # Final summary
    print("\n" + "=" * 60)
    print("Final Results")
    print("=" * 60)
    print(f"  Classifier:  {'PASS' if classifier_ok else 'FAIL'}")
    print(f"  vLLM:        {'PASS' if vllm_ok else 'SKIP (server not running)'}")
    print(f"  Analysis:    {'PASS' if analysis_ok else 'FAIL'}")
    print()

    if classifier_ok and analysis_ok:
        print("Core pipeline is working! You can proceed with Harbor evaluation.")
        if not vllm_ok:
            print("Start vLLM server before running: bash start_server.sh")
    else:
        print("Some tests failed. Please fix before proceeding.")
        sys.exit(1)


if __name__ == "__main__":
    main()
