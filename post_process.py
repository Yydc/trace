"""
Post-processor: merge Harbor's reward/test results with our trace files.

After Harbor runs tests, it produces result.json and verifier/reward.txt
for each trial. This script reads those and updates our trace files with
the actual pass/fail status and test output.

Usage:
    python post_process.py --harbor-jobs-dir PATH --traces-dir PATH
"""

import argparse
import json
from pathlib import Path

try:
    from failure_classifier import FailureClassifier
    from taxonomy import TaskTrace, TurnRecord
except ImportError:
    from classifier.failure_classifier import FailureClassifier
    from classifier.taxonomy import TaskTrace, TurnRecord


DEFAULT_HARBOR_JOBS_DIR = "/home/yuanqi_yao/agentic/agentic/projects/trace/results/harbor_jobs"
DEFAULT_TRACES_DIR = "/home/yuanqi_yao/agentic/agentic/projects/trace/results/traces"


def find_harbor_results(jobs_dir: str) -> dict:
    """Find all Harbor trial results and map task_id -> result."""
    results = {}
    jobs_path = Path(jobs_dir)

    # Harbor structure: jobs_dir/<timestamp>/<trial-name>/result.json
    for result_file in jobs_path.rglob("result.json"):
        trial_dir = result_file.parent

        # Skip the job-level result.json
        if trial_dir == jobs_path or trial_dir.name.startswith("20"):
            continue

        try:
            with open(result_file) as f:
                result = json.load(f)
        except (json.JSONDecodeError, FileNotFoundError):
            continue

        task_id = result.get("task_id") or trial_dir.name

        # Read test output
        test_stdout = ""
        test_stderr = ""
        verifier_dir = trial_dir / "verifier"
        if (verifier_dir / "test-stdout.txt").exists():
            test_stdout = (verifier_dir / "test-stdout.txt").read_text()[:5000]
        if (verifier_dir / "test-stderr.txt").exists():
            test_stderr = (verifier_dir / "test-stderr.txt").read_text()[:5000]

        # Read reward
        reward = None
        reward_file = verifier_dir / "reward.txt"
        if reward_file.exists():
            try:
                reward_text = reward_file.read_text().strip()
                # Could be JSON or plain number
                if reward_text.startswith("{"):
                    reward_data = json.loads(reward_text)
                    reward = reward_data.get("pass", reward_data.get("reward", 0))
                else:
                    reward = float(reward_text)
            except (ValueError, json.JSONDecodeError):
                pass

        passed = result.get("success", False) or (reward is not None and reward > 0)

        results[task_id] = {
            "passed": passed,
            "reward": reward,
            "test_stdout": test_stdout,
            "test_stderr": test_stderr,
            "harbor_result": result,
        }

    return results


def update_traces(traces_dir: str, harbor_results: dict) -> int:
    """Update trace files with Harbor results and re-classify."""
    traces_path = Path(traces_dir)
    updated_count = 0

    for trace_file in sorted(traces_path.glob("*.json")):
        if trace_file.name.endswith("_atif.json"):
            continue

        with open(trace_file) as f:
            trace = json.load(f)

        task_id = trace.get("task_id", "")

        # Try to match with Harbor results
        harbor = None
        for hid, hresult in harbor_results.items():
            # Fuzzy matching: Harbor task IDs might differ from our extracted ones
            if hid in task_id or task_id in hid:
                harbor = hresult
                break

        if harbor:
            trace["passed"] = harbor["passed"]
            trace["reward"] = harbor["reward"]
            trace["test_stdout"] = harbor["test_stdout"]
            trace["test_stderr"] = harbor["test_stderr"]

            # Re-classify with updated pass/fail
            # Build a minimal TaskTrace for re-classification
            task_trace = TaskTrace(
                task_id=task_id,
                model=trace.get("model", ""),
                passed=harbor["passed"],
                test_stdout=harbor["test_stdout"],
                test_stderr=harbor["test_stderr"],
            )
            for t in trace.get("turns", []):
                task_trace.turns.append(TurnRecord(
                    turn_id=t.get("turn_id", 0),
                    command=t.get("command", ""),
                    stdout=t.get("stdout", ""),
                    stderr=t.get("stderr", ""),
                    exit_code=t.get("exit_code", 0),
                ))

            FailureClassifier.classify_and_annotate(task_trace)

            if task_trace.failure_classification:
                trace["failure_classification"] = task_trace.failure_classification.to_dict()

            # Update turn stages
            for i, turn_record in enumerate(task_trace.turns):
                if i < len(trace.get("turns", [])):
                    trace["turns"][i]["stage"] = turn_record.stage
                    trace["turns"][i]["error_type"] = turn_record.error_type

            # Save updated trace
            with open(trace_file, "w") as f:
                json.dump(trace, f, indent=2, ensure_ascii=False)

            updated_count += 1
            status = "PASS" if harbor["passed"] else "FAIL"
            cls = trace.get("failure_classification", {})
            print(f"  [{status}] {task_id}: {cls.get('category', '?')} / {cls.get('subtype', '?')}")

    return updated_count


def main():
    parser = argparse.ArgumentParser(description="Post-process Harbor results")
    parser.add_argument("--harbor-jobs-dir", default=DEFAULT_HARBOR_JOBS_DIR)
    parser.add_argument("--traces-dir", default=DEFAULT_TRACES_DIR)
    args = parser.parse_args()

    print(f"Finding Harbor results in {args.harbor_jobs_dir}...")
    harbor_results = find_harbor_results(args.harbor_jobs_dir)
    print(f"Found {len(harbor_results)} Harbor trial results")

    if not harbor_results:
        # Try to find the latest run directory
        jobs_path = Path(args.harbor_jobs_dir)
        if jobs_path.exists():
            runs = sorted([d for d in jobs_path.iterdir() if d.is_dir()], reverse=True)
            if runs:
                print(f"Trying latest run: {runs[0]}")
                harbor_results = find_harbor_results(str(runs[0]))
                print(f"Found {len(harbor_results)} results in latest run")

    print(f"\nUpdating traces in {args.traces_dir}...")
    updated = update_traces(args.traces_dir, harbor_results)
    print(f"\nUpdated {updated} trace files")


if __name__ == "__main__":
    main()
