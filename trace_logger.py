"""
Trace Logger: records every agent-environment interaction for post-hoc analysis.

Writes ATIF-compatible trajectory files and our extended trace format.
"""

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

try:
    from taxonomy import TaskTrace, TurnRecord
except ImportError:
    from classifier.taxonomy import TaskTrace, TurnRecord


class TraceLogger:
    """Records full execution traces for a single task."""

    def __init__(self, task_id: str, model_name: str, output_dir: str):
        self.task_id = task_id
        self.model_name = model_name
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.trace = TaskTrace(
            task_id=task_id,
            model=model_name,
            timestamp=datetime.now(timezone.utc).isoformat(),
        )
        self._turn_counter = 0
        self._start_time = time.time()

    def record_turn(
        self,
        llm_input_messages: list,
        llm_output: str,
        llm_reasoning: str,
        command: str,
        stdout: str,
        stderr: str,
        exit_code: int,
        input_tokens: int = 0,
        output_tokens: int = 0,
    ) -> TurnRecord:
        """Record a single turn of agent-environment interaction."""
        self._turn_counter += 1
        turn_start = time.time()

        turn = TurnRecord(
            turn_id=self._turn_counter,
            timestamp=datetime.now(timezone.utc).isoformat(),
            llm_input_messages=llm_input_messages,
            llm_output=llm_output,
            llm_reasoning=llm_reasoning,
            command=command,
            stdout=stdout,
            stderr=stderr,
            exit_code=exit_code,
            time_sec=round(time.time() - turn_start, 3),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )
        self.trace.turns.append(turn)
        self.trace.total_turns = self._turn_counter
        self.trace.total_input_tokens += input_tokens
        self.trace.total_output_tokens += output_tokens

        return turn

    def set_result(
        self,
        passed: bool,
        reward: Optional[float] = None,
        test_stdout: str = "",
        test_stderr: str = "",
    ):
        """Set the final result of the task."""
        self.trace.passed = passed
        self.trace.reward = reward
        self.trace.test_stdout = test_stdout
        self.trace.test_stderr = test_stderr
        self.trace.total_time_sec = round(time.time() - self._start_time, 2)

    def save(self) -> Path:
        """Save the trace to disk."""
        # Save our extended trace format
        trace_path = self.output_dir / f"{self.task_id}.json"
        with open(trace_path, "w") as f:
            json.dump(self.trace.to_dict(), f, indent=2, ensure_ascii=False)

        # Also save ATIF-compatible trajectory
        atif_path = self.output_dir / f"{self.task_id}_atif.json"
        atif = self._to_atif()
        with open(atif_path, "w") as f:
            json.dump(atif, f, indent=2, ensure_ascii=False)

        return trace_path

    def _to_atif(self) -> dict:
        """Convert trace to ATIF v1.5 compatible format."""
        steps = []

        # System prompt step
        steps.append({
            "step_index": 0,
            "timestamp": self.trace.timestamp,
            "source": "system",
            "content": "TerminalBench task agent",
        })

        # User instruction step
        steps.append({
            "step_index": 1,
            "timestamp": self.trace.timestamp,
            "source": "user",
            "content": f"Task: {self.task_id}",
        })

        # Agent turns
        for i, turn in enumerate(self.trace.turns):
            # Agent response
            step = {
                "step_index": 2 + i * 2,
                "timestamp": turn.timestamp,
                "source": "agent",
                "content": turn.llm_output,
                "tool_calls": [{
                    "tool_name": "bash",
                    "tool_input": {"command": turn.command},
                }] if turn.command else [],
                "observations": [{
                    "tool_name": "bash",
                    "result": {
                        "stdout": turn.stdout[:3000],
                        "stderr": turn.stderr[:3000],
                        "exit_code": turn.exit_code,
                    },
                }] if turn.command else [],
                "metrics": {
                    "prompt_tokens": turn.input_tokens,
                    "completion_tokens": turn.output_tokens,
                },
                "extra": {
                    "stage": turn.stage,
                    "error_type": turn.error_type,
                    "reasoning": turn.llm_reasoning[:500],
                },
            }
            steps.append(step)

        return {
            "atif_version": "ATIF-v1.5",
            "run_id": f"{self.task_id}_{self.trace.timestamp}",
            "agent": {
                "name": "QwenTraceAgent",
                "version": "1.0",
                "model": self.model_name,
            },
            "steps": steps,
            "final_metrics": {
                "total_prompt_tokens": self.trace.total_input_tokens,
                "total_completion_tokens": self.trace.total_output_tokens,
                "total_turns": self.trace.total_turns,
                "total_time_sec": self.trace.total_time_sec,
            },
            "extra": {
                "task_passed": self.trace.passed,
                "failure_classification": (
                    self.trace.failure_classification.to_dict()
                    if self.trace.failure_classification
                    else None
                ),
            },
        }
