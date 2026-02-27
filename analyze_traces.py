"""
Analyze TerminalBench traces and produce summary tables in the exact format
used in the GPT/Claude failure-type analysis.

Usage:
    python analyze_traces.py [--traces-dir PATH] [--output-dir PATH]
"""

import argparse
import json
from collections import Counter
from pathlib import Path

try:
    from taxonomy import FailureCategory, FailureSubtype, SUBTYPE_TO_CATEGORY
except ImportError:
    from classifier.taxonomy import FailureCategory, FailureSubtype, SUBTYPE_TO_CATEGORY


DEFAULT_TRACES_DIR = "/home/yuanqi_yao/agentic/agentic/projects/trace/results/traces"
DEFAULT_OUTPUT_DIR = "/home/yuanqi_yao/agentic/agentic/projects/trace/results/summary"


def load_traces(traces_dir: str) -> list[dict]:
    """Load all trace JSON files from directory."""
    traces = []
    trace_dir = Path(traces_dir)
    for f in sorted(trace_dir.glob("*.json")):
        if f.name.endswith("_atif.json"):
            continue
        with open(f) as fh:
            traces.append(json.load(fh))
    return traces


def reclassify_if_needed(traces: list[dict]) -> list[dict]:
    """Re-run classifier on traces that may have updated pass/fail from Harbor."""
    updated = []
    for t in traces:
        # If passed but has classification as non-None, fix it
        if t.get("passed") and t.get("failure_classification", {}).get("category") != "None":
            t["failure_classification"] = {
                "category": "None",
                "subtype": "None",
                "first_error_turn": None,
                "error_message": "",
                "stderr_snippet": "",
                "command_that_failed": "",
                "confidence": 1.0,
            }
        updated.append(t)
    return updated


def compute_failure_distribution(traces: list[dict]) -> dict:
    """Compute failure category and subtype distributions."""
    # Only count failed tasks
    failed = [t for t in traces if not t.get("passed", False)]
    total_failed = len(failed)

    if total_failed == 0:
        return {
            "total_tasks": len(traces),
            "total_passed": len(traces),
            "total_failed": 0,
            "pass_rate": 100.0,
            "category_distribution": {},
            "subtype_distribution": {},
        }

    # Count categories
    cat_counts = Counter()
    sub_counts = Counter()

    for t in failed:
        cls = t.get("failure_classification", {})
        cat = cls.get("category", "Other")
        sub = cls.get("subtype", "Other failures")
        cat_counts[cat] += 1
        sub_counts[sub] += 1

    # Convert to percentages
    cat_pct = {k: round(v / total_failed * 100, 1) for k, v in cat_counts.most_common()}
    sub_pct = {k: round(v / total_failed * 100, 1) for k, v in sub_counts.most_common()}

    return {
        "total_tasks": len(traces),
        "total_passed": len(traces) - total_failed,
        "total_failed": total_failed,
        "pass_rate": round((len(traces) - total_failed) / len(traces) * 100, 1),
        "category_distribution": cat_pct,
        "subtype_distribution": sub_pct,
    }


def compute_stage_distribution(traces: list[dict]) -> dict:
    """Compute distribution of execution stages across all turns."""
    stage_counts = Counter()
    error_stage_counts = Counter()  # Stages where errors occurred

    for t in traces:
        for turn in t.get("turns", []):
            stage = turn.get("stage", "UNKNOWN")
            stage_counts[stage] += 1
            if turn.get("error_type"):
                error_stage_counts[stage] += 1

    total_turns = sum(stage_counts.values())
    total_errors = sum(error_stage_counts.values())

    return {
        "total_turns": total_turns,
        "stage_distribution": {
            k: round(v / total_turns * 100, 1)
            for k, v in stage_counts.most_common()
        } if total_turns > 0 else {},
        "error_by_stage": {
            k: round(v / total_errors * 100, 1)
            for k, v in error_stage_counts.most_common()
        } if total_errors > 0 else {},
    }


def compute_cause_grouping(sub_pct: dict) -> dict:
    """
    Compute the 'cause-style' grouping from Section B4 of the analysis.

    Groups:
    - Missing tools/paths = cmd not found + exec not found + file/dir not found + module not found + wrong interpreter
    - Syntax/usage = shell syntax + script syntax + unknown option
    - Runtime instability = app failure + segfault + non-zero exit + undefined symbols
    - External/Test = HTTP 404 + assert error
    """
    missing = sum(sub_pct.get(s, 0) for s in [
        "Command not found", "Executable not found",
        "File not found", "Dir not found",
        "Module not found", "Wrong interpreter",
    ])
    syntax = sum(sub_pct.get(s, 0) for s in [
        "Shell syntax error", "Script syntax errors", "Unknown option",
    ])
    runtime = sum(sub_pct.get(s, 0) for s in [
        "App failure", "Segmentation fault",
        "Non-zero exit code", "Undefined symbols",
    ])
    external_test = sum(sub_pct.get(s, 0) for s in [
        "HTTP 404", "Assert error", "Test failure",
        "Connection refused", "DNS resolution failed",
    ])

    return {
        "Missing tools/paths": round(missing, 1),
        "Syntax/usage": round(syntax, 1),
        "Runtime instability": round(runtime, 1),
        "External/Test": round(external_test, 1),
    }


def compute_env_dependency_split(cat_pct: dict) -> dict:
    """
    Compute the Stage-of-failure view from Section B2.

    Groups:
    - Env/Dependency = Invocation + Filesystem + REPL + Toolchain + Data
    - Runtime+Network = Runtime + Network
    - Testing
    - Other
    """
    env_dep = sum(cat_pct.get(c, 0) for c in [
        "Invocation", "Filesystem", "REPL", "Toolchain", "Data",
    ])
    runtime_net = sum(cat_pct.get(c, 0) for c in [
        "Runtime", "Network",
    ])
    testing = cat_pct.get("Testing", 0)
    other = cat_pct.get("Other", 0)

    return {
        "Env/Dependency": round(env_dep, 1),
        "Runtime+Network": round(runtime_net, 1),
        "Testing": round(testing, 1),
        "Other": round(other, 1),
    }


def format_inner_ring_table(model_name: str, cat_pct: dict) -> str:
    """Format the inner ring table (Section A1 / B1 style)."""
    cats = ["Invocation", "Runtime", "REPL", "Filesystem", "Network", "Testing", "Toolchain", "Data", "Other"]
    header = f"| {'Model':<25} | " + " | ".join(f"{c:>10}" for c in cats) + " |"
    sep = f"| {'-'*25} | " + " | ".join(f"{'-'*10}" for _ in cats) + " |"
    row = f"| {model_name:<25} | " + " | ".join(
        f"{cat_pct.get(c, 0):>9.1f}%" for c in cats
    ) + " |"
    return f"{header}\n{sep}\n{row}"


def format_subtype_table(model_name: str, sub_pct: dict) -> str:
    """Format the top subtypes table (Section A2 style)."""
    # Get top 5 subtypes excluding "Others" and "Other"
    filtered = {k: v for k, v in sub_pct.items()
                if "Others" not in k and k != "Other failures" and k != "None"}
    sorted_subs = sorted(filtered.items(), key=lambda x: x[1], reverse=True)[:5]

    lines = [f"| {'Model':<25} | {'Subtype':<30} | {'%':>8} |"]
    lines.append(f"| {'-'*25} | {'-'*30} | {'-'*8} |")
    for sub, pct in sorted_subs:
        lines.append(f"| {model_name:<25} | {sub:<30} | {pct:>7.1f}% |")
    return "\n".join(lines)


def generate_full_report(traces: list[dict], model_name: str) -> str:
    """Generate a full analysis report."""
    dist = compute_failure_distribution(traces)

    report = []
    report.append(f"# TerminalBench 2.0 Failure Analysis: {model_name}")
    report.append(f"")
    report.append(f"**Total tasks**: {dist['total_tasks']}")
    report.append(f"**Passed**: {dist['total_passed']} ({dist['pass_rate']}%)")
    report.append(f"**Failed**: {dist['total_failed']} ({100 - dist['pass_rate']}%)")
    report.append(f"")

    if dist['total_failed'] == 0:
        report.append("No failures to analyze!")
        return "\n".join(report)

    # Inner ring
    report.append("## 1) High-level failure mix (inner ring)")
    report.append("")
    report.append(format_inner_ring_table(model_name, dist["category_distribution"]))
    report.append("")

    # Outer ring - top subtypes
    report.append("## 2) Top actionable subtypes (outer ring)")
    report.append("")
    report.append(format_subtype_table(model_name, dist["subtype_distribution"]))
    report.append("")

    # Stage-of-failure view
    env_split = compute_env_dependency_split(dist["category_distribution"])
    report.append("## 3) Stage-of-failure view")
    report.append("")
    report.append(f"| {'Group':<20} | {'%':>8} |")
    report.append(f"| {'-'*20} | {'-'*8} |")
    for group, pct in env_split.items():
        report.append(f"| {group:<20} | {pct:>7.1f}% |")
    report.append("")

    # Cause-style grouping
    cause = compute_cause_grouping(dist["subtype_distribution"])
    report.append("## 4) Cause-style grouping (remediation priorities)")
    report.append("")
    report.append(f"| {'Cause Group':<25} | {'%':>8} |")
    report.append(f"| {'-'*25} | {'-'*8} |")
    for group, pct in cause.items():
        report.append(f"| {group:<25} | {pct:>7.1f}% |")
    report.append("")

    # Stage distribution
    stage_dist = compute_stage_distribution(traces)
    report.append("## 5) Execution stage distribution (all turns)")
    report.append("")
    report.append(f"Total turns across all tasks: {stage_dist['total_turns']}")
    report.append("")
    report.append(f"| {'Stage':<15} | {'All turns %':>12} | {'Error turns %':>14} |")
    report.append(f"| {'-'*15} | {'-'*12} | {'-'*14} |")
    for stage in ["GROUNDING", "EXECUTION", "VALIDATION", "UNKNOWN"]:
        all_pct = stage_dist["stage_distribution"].get(stage, 0)
        err_pct = stage_dist["error_by_stage"].get(stage, 0)
        report.append(f"| {stage:<15} | {all_pct:>11.1f}% | {err_pct:>13.1f}% |")
    report.append("")

    # Full subtype breakdown
    report.append("## 6) Complete subtype breakdown")
    report.append("")
    report.append(f"| {'Subtype':<35} | {'Category':<15} | {'%':>8} |")
    report.append(f"| {'-'*35} | {'-'*15} | {'-'*8} |")
    for sub, pct in sorted(dist["subtype_distribution"].items(), key=lambda x: -x[1]):
        # Find category for this subtype
        cat = "?"
        for st in FailureSubtype:
            if st.value == sub:
                cat = SUBTYPE_TO_CATEGORY.get(st, FailureCategory.OTHER).value
                break
        report.append(f"| {sub:<35} | {cat:<15} | {pct:>7.1f}% |")
    report.append("")

    # Per-task details for failed tasks
    failed = [t for t in traces if not t.get("passed", False)]
    report.append("## 7) Per-task failure details")
    report.append("")
    report.append(f"| {'Task ID':<35} | {'Category':<15} | {'Subtype':<30} | {'Turns':>6} | {'Command':<40} |")
    report.append(f"| {'-'*35} | {'-'*15} | {'-'*30} | {'-'*6} | {'-'*40} |")
    for t in failed:
        cls = t.get("failure_classification", {})
        cmd = cls.get("command_that_failed", "")[:40]
        report.append(
            f"| {t['task_id']:<35} | {cls.get('category', '?'):<15} | "
            f"{cls.get('subtype', '?'):<30} | {t.get('total_turns', 0):>6} | {cmd:<40} |"
        )

    return "\n".join(report)


def main():
    parser = argparse.ArgumentParser(description="Analyze TerminalBench traces")
    parser.add_argument("--traces-dir", default=DEFAULT_TRACES_DIR)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--model-name", default="Qwen3.5-27B")
    args = parser.parse_args()

    print(f"Loading traces from {args.traces_dir}...")
    traces = load_traces(args.traces_dir)
    print(f"Loaded {len(traces)} traces")

    if not traces:
        print("No traces found!")
        return

    traces = reclassify_if_needed(traces)

    # Generate report
    report = generate_full_report(traces, args.model_name)

    # Save report
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    report_path = output_dir / "failure_analysis_report.md"
    with open(report_path, "w") as f:
        f.write(report)
    print(f"Report saved to {report_path}")

    # Save raw distribution data as JSON
    dist = compute_failure_distribution(traces)
    dist["cause_grouping"] = compute_cause_grouping(dist["subtype_distribution"])
    dist["stage_view"] = compute_env_dependency_split(dist["category_distribution"])
    dist["stage_distribution"] = compute_stage_distribution(traces)
    dist["model_name"] = args.model_name

    json_path = output_dir / "failure_distribution.json"
    with open(json_path, "w") as f:
        json.dump(dist, f, indent=2)
    print(f"Distribution data saved to {json_path}")


if __name__ == "__main__":
    main()
