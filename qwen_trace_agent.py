"""
QwenTraceAgent: Custom Harbor BaseAgent for Qwen3.5-27B.

This agent:
1. Uses vLLM-served Qwen3.5-27B via OpenAI-compatible API
2. Implements a ReAct-style loop (think -> command -> observe -> repeat)
3. Records every interaction in our extended trace format
4. Classifies failures post-hoc using the GPT/Claude taxonomy

Usage with Harbor:
    harbor run -d "terminal-bench@2.0" \
        --agent-import-path qwen_trace_agent:QwenTraceAgent \
        --model Qwen3.5-27B \
        --n-concurrent 2
"""

import asyncio
import os
import re
import time
from typing import Optional

from openai import AsyncOpenAI

# Harbor imports
try:
    from harbor.agents.base import BaseAgent
    from harbor.environments.base import BaseEnvironment
    from harbor.models.agent import AgentContext
except ImportError:
    # For standalone testing without harbor installed
    print("[WARN] Harbor not installed, using stub classes")
    class BaseAgent:
        SUPPORTS_ATIF = True
        @staticmethod
        def name(): return ""
        def version(self): return ""
        async def setup(self, env): pass
        async def run(self, inst, env, ctx): pass
    class BaseEnvironment:
        async def exec(self, cmd, **kwargs): return type('R', (), {'stdout': '', 'stderr': '', 'exit_code': 0})()
    class AgentContext:
        cost_usd = 0
        n_input_tokens = 0
        n_output_tokens = 0

# Local imports
try:
    from trace_logger import TraceLogger
    from failure_classifier import FailureClassifier
except ImportError:
    from agent.trace_logger import TraceLogger
    from classifier.failure_classifier import FailureClassifier


# ── Configuration ────────────────────────────────────────────────────

VLLM_BASE_URL = os.environ.get("VLLM_BASE_URL", "http://localhost:8000/v1")
VLLM_API_KEY = os.environ.get("VLLM_API_KEY", "not-needed")
DEFAULT_MODEL = os.environ.get("QWEN_MODEL_NAME", "Qwen3.5-27B")
MAX_TURNS = int(os.environ.get("MAX_TURNS", "30"))
COMMAND_TIMEOUT = int(os.environ.get("COMMAND_TIMEOUT", "120"))
RESULTS_DIR = os.environ.get(
    "RESULTS_DIR",
    "/home/yuanqi_yao/agentic/agentic/projects/trace/results/traces"
)

# ── System Prompt ────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are an expert terminal agent. You solve tasks by executing bash commands in a Linux container.

## Rules
1. Think step by step about what needs to be done.
2. Execute ONE command at a time and observe the output before proceeding.
3. Before running a program, check that required tools/dependencies are installed.
4. If a command fails, analyze the error and try a different approach.
5. When you believe the task is complete, output: <DONE>

## Response Format
Always respond in this exact format:

<THOUGHT>
Your reasoning about what to do next.
</THOUGHT>

<COMMAND>
the bash command to execute
</COMMAND>

Or if the task is complete:

<THOUGHT>
The task is complete because...
</THOUGHT>

<DONE>
"""


class QwenTraceAgent(BaseAgent):
    """Harbor-compatible agent using local vLLM-served Qwen3.5-27B."""

    SUPPORTS_ATIF = True

    def __init__(self, model: Optional[str] = None, **kwargs):
        super().__init__(**kwargs)
        self._model = model or DEFAULT_MODEL
        # Handle the model name for vLLM (strip provider prefix)
        self._vllm_model = self._model.split("/")[-1] if "/" in self._model else self._model
        self._client = AsyncOpenAI(
            base_url=VLLM_BASE_URL,
            api_key=VLLM_API_KEY,
        )

    @staticmethod
    def name() -> str:
        return "qwen-trace-agent"

    def version(self) -> str:
        return "1.0.0"

    async def setup(self, environment: BaseEnvironment) -> None:
        """Setup: verify the environment is ready."""
        # Quick sanity check
        result = await environment.exec("echo 'agent ready'", timeout=10)
        if result.exit_code != 0:
            raise RuntimeError(f"Environment setup failed: {result.stderr}")

    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        """
        Main agent loop: ReAct-style with full trace recording.
        """
        # Determine task_id from instruction or context
        task_id = self._extract_task_id(instruction)

        # Initialize trace logger
        logger = TraceLogger(
            task_id=task_id,
            model_name=self._model,
            output_dir=RESULTS_DIR,
        )

        # Build initial conversation
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Complete the following task:\n\n{instruction}"},
        ]

        total_input_tokens = 0
        total_output_tokens = 0

        try:
            for turn_idx in range(MAX_TURNS):
                # ── 1. Call LLM ──────────────────────────────────────
                try:
                    response = await self._call_llm(messages)
                except Exception as e:
                    # LLM call failed - record and break
                    logger.record_turn(
                        llm_input_messages=messages[-1:],
                        llm_output=f"[LLM ERROR: {str(e)}]",
                        llm_reasoning="",
                        command="",
                        stdout="",
                        stderr=str(e),
                        exit_code=-1,
                    )
                    break

                assistant_text = response.choices[0].message.content or ""
                input_tokens = response.usage.prompt_tokens if response.usage else 0
                output_tokens = response.usage.completion_tokens if response.usage else 0
                total_input_tokens += input_tokens
                total_output_tokens += output_tokens

                # ── 2. Parse response ────────────────────────────────
                thought = self._extract_tag(assistant_text, "THOUGHT")
                command = self._extract_tag(assistant_text, "COMMAND")
                is_done = "<DONE>" in assistant_text

                # Add assistant message to conversation
                messages.append({"role": "assistant", "content": assistant_text})

                if is_done or not command:
                    # Agent thinks task is done (or gave no command)
                    logger.record_turn(
                        llm_input_messages=[messages[-2]] if len(messages) > 1 else [],
                        llm_output=assistant_text,
                        llm_reasoning=thought,
                        command="",
                        stdout="",
                        stderr="",
                        exit_code=0,
                        input_tokens=input_tokens,
                        output_tokens=output_tokens,
                    )
                    break

                # ── 3. Execute command ───────────────────────────────
                try:
                    exec_result = await environment.exec(
                        command.strip(),
                        timeout=COMMAND_TIMEOUT,
                    )
                    stdout = exec_result.stdout or ""
                    stderr = exec_result.stderr or ""
                    exit_code = exec_result.exit_code
                except asyncio.TimeoutError:
                    stdout = ""
                    stderr = f"[TIMEOUT after {COMMAND_TIMEOUT}s]"
                    exit_code = 124
                except Exception as e:
                    stdout = ""
                    stderr = f"[EXEC ERROR: {str(e)}]"
                    exit_code = 1

                # ── 4. Record turn ───────────────────────────────────
                logger.record_turn(
                    llm_input_messages=[messages[-2]] if len(messages) > 1 else [],
                    llm_output=assistant_text,
                    llm_reasoning=thought,
                    command=command.strip(),
                    stdout=stdout,
                    stderr=stderr,
                    exit_code=exit_code,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                )

                # ── 5. Feed observation back to LLM ─────────────────
                # Truncate long outputs to stay within context window
                obs_stdout = stdout[:4000] if stdout else "(no output)"
                obs_stderr = stderr[:2000] if stderr else ""

                observation = f"[Exit code: {exit_code}]\n"
                if obs_stdout.strip():
                    observation += f"STDOUT:\n{obs_stdout}\n"
                if obs_stderr.strip():
                    observation += f"STDERR:\n{obs_stderr}\n"

                messages.append({"role": "user", "content": observation})

        except Exception as e:
            # Unexpected error in the agent loop
            logger.record_turn(
                llm_input_messages=[],
                llm_output=f"[AGENT LOOP ERROR: {str(e)}]",
                llm_reasoning="",
                command="",
                stdout="",
                stderr=str(e),
                exit_code=-1,
            )

        # ── Finalize ─────────────────────────────────────────────────
        # Note: Harbor will set pass/fail after running tests.
        # We record partial result here; the post-processing will update it.
        logger.set_result(passed=False)  # Will be updated by post-processor

        # Classify failure and annotate trace
        FailureClassifier.classify_and_annotate(logger.trace)

        # Save trace
        trace_path = logger.save()

        # Populate AgentContext for Harbor
        context.n_input_tokens = total_input_tokens
        context.n_output_tokens = total_output_tokens

        print(f"[QwenTraceAgent] Task {task_id}: {logger.trace.total_turns} turns, "
              f"trace saved to {trace_path}")

    async def _call_llm(self, messages: list) -> object:
        """Call the vLLM server."""
        response = await self._client.chat.completions.create(
            model=self._vllm_model,
            messages=messages,
            max_tokens=2048,
            temperature=0.6,
            top_p=0.95,
        )
        return response

    @staticmethod
    def _extract_tag(text: str, tag: str) -> str:
        """Extract content between <TAG>...</TAG>."""
        pattern = rf"<{tag}>(.*?)</{tag}>"
        match = re.search(pattern, text, re.DOTALL)
        return match.group(1).strip() if match else ""

    @staticmethod
    def _extract_task_id(instruction: str) -> str:
        """Extract or generate a task ID from the instruction."""
        # Try to find a task ID in the instruction
        words = instruction.split()[:5]
        task_id = "_".join(w.lower().replace("/", "-") for w in words if w.isalnum())
        if not task_id:
            task_id = f"task_{int(time.time())}"
        return task_id[:50]
