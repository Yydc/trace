"""
Cross-family comparison: Qwen3.5-27B vs GPT vs Claude.

Loads our Qwen results + hardcoded GPT/Claude data from the paper analysis,
and produces the same comparison tables as Sections B1-B4.

Usage:
    python compare_with_sota.py [--qwen-dist PATH]
"""

import argparse
import json
from pathlib import Path

DEFAULT_QWEN_DIST = "/home/yuanqi_yao/agentic/agentic/projects/trace/results/summary/failure_distribution.json"
DEFAULT_OUTPUT = "/home/yuanqi_yao/agentic/agentic/projects/trace/results/summary/cross_family_comparison.md"

# ── Hardcoded SOTA data from paper analysis ──────────────────────────

SOTA_DATA = {
    "GPT-5.2": {
        "category": {
            "Invocation": 45.9, "Filesystem": 16.9, "REPL": 13.1,
            "Runtime": 14.6, "Network": 0.0, "Testing": 0.0,
            "Toolchain": 0.0, "Data": 0.0, "Other": 9.6,
        },
        "subtype": {
            "Command not found": 29.4, "Executable not found": 7.0,
            "File not found": 13.8, "Module not found": 9.7,
            "Unknown option": 5.0, "App failure": 7.7,
        },
        "cause": {
            "Missing tools/paths": 59.9, "Syntax/usage": 5.0,
            "Runtime instability": 7.7, "External/Test": 0.0,
        },
        "stage_view": {
            "Env/Dependency": 75.9, "Runtime+Network": 14.6,
            "Testing": 0.0, "Other": 9.6,
        },
    },
    "GPT-5": {
        "category": {
            "Invocation": 39.1, "Filesystem": 22.3, "REPL": 10.1,
            "Runtime": 6.0, "Network": 8.6, "Testing": 0.0,
            "Toolchain": 0.0, "Data": 0.0, "Other": 14.0,
        },
        "subtype": {
            "Command not found": 28.6, "File not found": 18.5,
            "HTTP 404": 5.7, "Script syntax errors": 4.3,
            "Executable not found": 5.0,
        },
        "cause": {
            "Missing tools/paths": 52.1, "Syntax/usage": 4.3,
            "Runtime instability": 0.0, "External/Test": 5.7,
        },
        "stage_view": {
            "Env/Dependency": 71.5, "Runtime+Network": 14.6,
            "Testing": 0.0, "Other": 14.0,
        },
    },
    "GPT-5-Codex": {
        "category": {
            "Invocation": 39.4, "Filesystem": 19.3, "REPL": 17.7,
            "Runtime": 7.9, "Network": 0.0, "Testing": 0.0,
            "Toolchain": 0.0, "Data": 5.2, "Other": 10.4,
        },
        "subtype": {
            "Command not found": 37.3, "Module not found": 15.6,
            "File not found": 14.1, "App failure": 6.6,
        },
        "cause": {
            "Missing tools/paths": 67.0, "Syntax/usage": 0.0,
            "Runtime instability": 6.6, "External/Test": 0.0,
        },
        "stage_view": {
            "Env/Dependency": 76.4, "Runtime+Network": 7.9,
            "Testing": 0.0, "Other": 15.6,
        },
    },
    "Claude Opus 4.5": {
        "category": {
            "Invocation": 34.0, "Filesystem": 0.0, "REPL": 17.2,
            "Runtime": 22.9, "Network": 8.1, "Testing": 5.1,
            "Toolchain": 0.0, "Data": 0.0, "Other": 12.7,
        },
        "subtype": {
            "Command not found": 26.7, "App failure": 9.6,
            "Segmentation fault": 7.4, "Module not found": 7.4,
            "Script syntax errors": 5.0, "Assert error": 4.3,
            "HTTP 404": 3.3, "Executable not found": 3.1,
        },
        "cause": {
            "Missing tools/paths": 37.2, "Syntax/usage": 5.0,
            "Runtime instability": 20.2, "External/Test": 7.6,
        },
        "stage_view": {
            "Env/Dependency": 51.2, "Runtime+Network": 31.0,
            "Testing": 5.1, "Other": 12.7,
        },
    },
    "Claude Opus 4.1": {
        "category": {
            "Invocation": 38.0, "Filesystem": 7.4, "REPL": 15.8,
            "Runtime": 22.8, "Network": 0.0, "Testing": 6.0,
            "Toolchain": 0.0, "Data": 0.0, "Other": 10.0,
        },
        "subtype": {
            "Command not found": 24.4, "App failure": 16.2,
            "File not found": 6.4, "Module not found": 6.2,
            "Assert error": 6.0, "Script syntax errors": 5.4,
            "Executable not found": 4.8, "Segmentation fault": 3.9,
            "Unknown option": 3.8, "Wrong interpreter": 3.6,
        },
        "cause": {
            "Missing tools/paths": 45.4, "Syntax/usage": 9.2,
            "Runtime instability": 23.7, "External/Test": 6.0,
        },
        "stage_view": {
            "Env/Dependency": 61.2, "Runtime+Network": 22.8,
            "Testing": 6.0, "Other": 10.0,
        },
    },
    "Claude Sonnet 4.5": {
        "category": {
            "Invocation": 37.1, "Filesystem": 7.2, "REPL": 13.2,
            "Runtime": 22.9, "Network": 0.0, "Testing": 5.9,
            "Toolchain": 0.0, "Data": 0.0, "Other": 13.8,
        },
        "subtype": {
            "Command not found": 25.1, "App failure": 13.3,
            "Module not found": 12.1, "File not found": 6.0,
            "Assert error": 5.9, "Shell syntax error": 4.8,
            "Executable not found": 4.4, "Non-zero exit code": 4.4,
            "Segmentation fault": 4.0,
        },
        "cause": {
            "Missing tools/paths": 47.6, "Syntax/usage": 4.8,
            "Runtime instability": 21.7, "External/Test": 5.9,
        },
        "stage_view": {
            "Env/Dependency": 57.5, "Runtime+Network": 22.9,
            "Testing": 5.9, "Other": 13.8,
        },
    },
    "Claude Haiku 4.5": {
        "category": {
            "Invocation": 24.5, "Filesystem": 10.6, "REPL": 16.8,
            "Runtime": 27.4, "Network": 0.0, "Testing": 0.0,
            "Toolchain": 6.2, "Data": 0.0, "Other": 14.4,
        },
        "subtype": {
            "Command not found": 19.3, "App failure": 16.5,
            "File not found": 9.1, "Module not found": 8.3,
            "Segmentation fault": 5.8,
        },
        "cause": {
            "Missing tools/paths": 36.7, "Syntax/usage": 4.3,
            "Runtime instability": 22.3, "External/Test": 0.0,
        },
        "stage_view": {
            "Env/Dependency": 58.1, "Runtime+Network": 27.4,
            "Testing": 0.0, "Other": 14.4,
        },
    },
}


def generate_comparison(qwen_dist: dict) -> str:
    """Generate cross-family comparison report."""
    model_name = qwen_dist.get("model_name", "Qwen3.5-27B")

    # Build Qwen data in same format as SOTA_DATA
    qwen_entry = {
        "category": qwen_dist.get("category_distribution", {}),
        "subtype": qwen_dist.get("subtype_distribution", {}),
        "cause": qwen_dist.get("cause_grouping", {}),
        "stage_view": qwen_dist.get("stage_view", {}),
    }

    all_models = {model_name: qwen_entry, **SOTA_DATA}

    report = []
    report.append("# Cross-Family Comparison: Qwen vs GPT vs Claude")
    report.append("")
    report.append(f"**Qwen model**: {model_name}")
    report.append(f"**Pass rate**: {qwen_dist.get('pass_rate', '?')}%")
    report.append(f"**Total tasks**: {qwen_dist.get('total_tasks', '?')}")
    report.append("")

    # ── B1: Macro-category comparison ────────────────────────────────
    report.append("## B1) Macro-category comparison (inner ring)")
    report.append("")
    cats = ["Invocation", "Filesystem", "REPL", "Runtime", "Network", "Testing", "Toolchain", "Other"]
    header = f"| {'Model':<25} | " + " | ".join(f"{c:>10}" for c in cats) + " |"
    sep = f"| {'-'*25} | " + " | ".join(f"{'-'*10}" for _ in cats) + " |"
    report.append(header)
    report.append(sep)

    # Qwen first, then selected SOTA models
    display_order = [
        model_name, "GPT-5.2", "GPT-5", "GPT-5-Codex",
        "Claude Opus 4.5", "Claude Opus 4.1", "Claude Sonnet 4.5", "Claude Haiku 4.5",
    ]
    for m in display_order:
        if m not in all_models:
            continue
        d = all_models[m]["category"]
        row = f"| **{m}**" + " " * (23 - len(m)) + " | "
        row += " | ".join(f"{d.get(c, 0):>9.1f}%" for c in cats)
        row += " |"
        report.append(row)
    report.append("")

    # ── B2: Stage-of-failure view ────────────────────────────────────
    report.append("## B2) Stage-of-failure view")
    report.append("")
    stages = ["Env/Dependency", "Runtime+Network", "Testing", "Other"]
    header = f"| {'Model':<25} | " + " | ".join(f"{s:>16}" for s in stages) + " |"
    sep = f"| {'-'*25} | " + " | ".join(f"{'-'*16}" for _ in stages) + " |"
    report.append(header)
    report.append(sep)

    for m in display_order:
        if m not in all_models:
            continue
        d = all_models[m]["stage_view"]
        row = f"| **{m}**" + " " * (23 - len(m)) + " | "
        row += " | ".join(f"{d.get(s, 0):>15.1f}%" for s in stages)
        row += " |"
        report.append(row)
    report.append("")

    # ── B4: Cause-style grouping ─────────────────────────────────────
    report.append("## B4) Cause-style grouping (remediation priorities)")
    report.append("")
    causes = ["Missing tools/paths", "Syntax/usage", "Runtime instability", "External/Test"]
    header = f"| {'Model':<25} | " + " | ".join(f"{c:>22}" for c in causes) + " |"
    sep = f"| {'-'*25} | " + " | ".join(f"{'-'*22}" for _ in causes) + " |"
    report.append(header)
    report.append(sep)

    for m in display_order:
        if m not in all_models:
            continue
        d = all_models[m]["cause"]
        row = f"| **{m}**" + " " * (23 - len(m)) + " | "
        row += " | ".join(f"{d.get(c, 0):>21.1f}%" for c in causes)
        row += " |"
        report.append(row)
    report.append("")

    # ── Key deltas ───────────────────────────────────────────────────
    report.append("## Key Deltas: Qwen vs SOTA")
    report.append("")

    qwen_sv = qwen_entry.get("stage_view", {})
    for ref_name in ["GPT-5.2", "Claude Opus 4.5"]:
        ref = SOTA_DATA[ref_name]["stage_view"]
        report.append(f"### {model_name} vs {ref_name}")
        report.append("")
        report.append(f"| {'Stage Group':<20} | {model_name:>15} | {ref_name:>15} | {'Δ':>10} |")
        report.append(f"| {'-'*20} | {'-'*15} | {'-'*15} | {'-'*10} |")
        for s in stages:
            q = qwen_sv.get(s, 0)
            r = ref.get(s, 0)
            delta = q - r
            sign = "+" if delta > 0 else ""
            report.append(f"| {s:<20} | {q:>14.1f}% | {r:>14.1f}% | {sign}{delta:>8.1f}pp |")
        report.append("")

    # ── Paradigm classification ──────────────────────────────────────
    report.append("## Failure Paradigm Classification")
    report.append("")
    env_dep = qwen_sv.get("Env/Dependency", 0)
    runtime = qwen_sv.get("Runtime+Network", 0)
    testing = qwen_sv.get("Testing", 0)

    if env_dep > 65:
        paradigm = "GPT-like (Front-loaded / Environment Blindness)"
    elif runtime > 25:
        paradigm = "Claude-like (Late-stage / Runtime Fragility)"
    elif env_dep > 55 and runtime > 20:
        paradigm = "Hybrid (both environment and runtime issues)"
    else:
        paradigm = "Mixed / Novel pattern"

    report.append(f"**{model_name} failure paradigm**: {paradigm}")
    report.append("")
    report.append(f"- Env/Dependency: {env_dep:.1f}% (GPT-5.2: 75.9%, Claude Opus 4.5: 51.2%)")
    report.append(f"- Runtime+Network: {runtime:.1f}% (GPT-5.2: 14.6%, Claude Opus 4.5: 31.0%)")
    report.append(f"- Testing: {testing:.1f}% (GPT-5.2: 0.0%, Claude Opus 4.5: 5.1%)")
    report.append("")

    return "\n".join(report)


def main():
    parser = argparse.ArgumentParser(description="Cross-family comparison")
    parser.add_argument("--qwen-dist", default=DEFAULT_QWEN_DIST)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    print(f"Loading Qwen distribution from {args.qwen_dist}...")
    with open(args.qwen_dist) as f:
        qwen_dist = json.load(f)

    report = generate_comparison(qwen_dist)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        f.write(report)
    print(f"Comparison report saved to {output_path}")


if __name__ == "__main__":
    main()
