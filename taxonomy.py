"""
Error Taxonomy for TerminalBench Failure Classification

This taxonomy matches exactly the categories used in the GPT/Claude 
failure-type analysis (Figures 15-25), enabling direct cross-family comparison.

Inner ring = coarse category
Outer ring = concrete subtype
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class FailureCategory(str, Enum):
    """Inner ring: coarse failure categories."""
    INVOCATION = "Invocation"
    FILESYSTEM = "Filesystem"
    REPL = "REPL"
    RUNTIME = "Runtime"
    NETWORK = "Network"
    TESTING = "Testing"
    TOOLCHAIN = "Toolchain"
    DATA = "Data"
    OTHER = "Other"
    NONE = "None"  # Task succeeded


class FailureSubtype(str, Enum):
    """Outer ring: concrete failure subtypes."""
    # Invocation subtypes
    COMMAND_NOT_FOUND = "Command not found"
    EXECUTABLE_NOT_FOUND = "Executable not found"
    UNKNOWN_OPTION = "Unknown option"
    WRONG_INTERPRETER = "Wrong interpreter"
    SHELL_SYNTAX_ERROR = "Shell syntax error"
    OTHERS_IN_INVOCATION = "Others in Invocation"

    # Filesystem subtypes
    FILE_NOT_FOUND = "File not found"
    DIR_NOT_FOUND = "Dir not found"
    PERMISSION_DENIED = "Permission denied"
    OTHERS_IN_FILESYSTEM = "Others in Filesystem"

    # REPL subtypes
    MODULE_NOT_FOUND = "Module not found"
    SCRIPT_SYNTAX_ERRORS = "Script syntax errors"
    UNDEFINED_SYMBOLS = "Undefined symbols"
    OTHERS_IN_REPL = "Others in REPL"

    # Runtime subtypes
    APP_FAILURE = "App failure"
    SEGMENTATION_FAULT = "Segmentation fault"
    NON_ZERO_EXIT_CODE = "Non-zero exit code"
    TIMEOUT = "Timeout"
    OTHERS_IN_RUNTIME = "Others in Runtime"

    # Network subtypes
    HTTP_404 = "HTTP 404"
    CONNECTION_REFUSED = "Connection refused"
    DNS_RESOLUTION_FAILED = "DNS resolution failed"
    OTHERS_IN_NETWORK = "Others in Network"

    # Testing subtypes
    ASSERT_ERROR = "Assert error"
    TEST_FAILURE = "Test failure"
    OTHERS_IN_TESTING = "Others in Testing"

    # Toolchain subtypes
    COMPILATION_ERROR = "Compilation error"
    LINKER_ERROR = "Linker error"
    OTHERS_IN_TOOLCHAIN = "Others in Toolchain"

    # Data subtypes
    INVALID_FORMAT = "Invalid format"
    EMPTY_CONTENT = "Empty content"
    OTHERS_IN_DATA = "Others in Data"

    # Other
    OTHER_FAILURES = "Other failures"
    NONE = "None"


# Mapping from subtype to category
SUBTYPE_TO_CATEGORY = {
    FailureSubtype.COMMAND_NOT_FOUND: FailureCategory.INVOCATION,
    FailureSubtype.EXECUTABLE_NOT_FOUND: FailureCategory.INVOCATION,
    FailureSubtype.UNKNOWN_OPTION: FailureCategory.INVOCATION,
    FailureSubtype.WRONG_INTERPRETER: FailureCategory.INVOCATION,
    FailureSubtype.SHELL_SYNTAX_ERROR: FailureCategory.INVOCATION,
    FailureSubtype.OTHERS_IN_INVOCATION: FailureCategory.INVOCATION,
    FailureSubtype.FILE_NOT_FOUND: FailureCategory.FILESYSTEM,
    FailureSubtype.DIR_NOT_FOUND: FailureCategory.FILESYSTEM,
    FailureSubtype.PERMISSION_DENIED: FailureCategory.FILESYSTEM,
    FailureSubtype.OTHERS_IN_FILESYSTEM: FailureCategory.FILESYSTEM,
    FailureSubtype.MODULE_NOT_FOUND: FailureCategory.REPL,
    FailureSubtype.SCRIPT_SYNTAX_ERRORS: FailureCategory.REPL,
    FailureSubtype.UNDEFINED_SYMBOLS: FailureCategory.REPL,
    FailureSubtype.OTHERS_IN_REPL: FailureCategory.REPL,
    FailureSubtype.APP_FAILURE: FailureCategory.RUNTIME,
    FailureSubtype.SEGMENTATION_FAULT: FailureCategory.RUNTIME,
    FailureSubtype.NON_ZERO_EXIT_CODE: FailureCategory.RUNTIME,
    FailureSubtype.TIMEOUT: FailureCategory.RUNTIME,
    FailureSubtype.OTHERS_IN_RUNTIME: FailureCategory.RUNTIME,
    FailureSubtype.HTTP_404: FailureCategory.NETWORK,
    FailureSubtype.CONNECTION_REFUSED: FailureCategory.NETWORK,
    FailureSubtype.DNS_RESOLUTION_FAILED: FailureCategory.NETWORK,
    FailureSubtype.OTHERS_IN_NETWORK: FailureCategory.NETWORK,
    FailureSubtype.ASSERT_ERROR: FailureCategory.TESTING,
    FailureSubtype.TEST_FAILURE: FailureCategory.TESTING,
    FailureSubtype.OTHERS_IN_TESTING: FailureCategory.TESTING,
    FailureSubtype.COMPILATION_ERROR: FailureCategory.TOOLCHAIN,
    FailureSubtype.LINKER_ERROR: FailureCategory.TOOLCHAIN,
    FailureSubtype.OTHERS_IN_TOOLCHAIN: FailureCategory.TOOLCHAIN,
    FailureSubtype.INVALID_FORMAT: FailureCategory.DATA,
    FailureSubtype.EMPTY_CONTENT: FailureCategory.DATA,
    FailureSubtype.OTHERS_IN_DATA: FailureCategory.DATA,
    FailureSubtype.OTHER_FAILURES: FailureCategory.OTHER,
    FailureSubtype.NONE: FailureCategory.NONE,
}


@dataclass
class FailureClassification:
    """Complete failure classification for a single task."""
    category: FailureCategory = FailureCategory.NONE
    subtype: FailureSubtype = FailureSubtype.NONE
    first_error_turn: Optional[int] = None
    error_message: str = ""
    stderr_snippet: str = ""
    command_that_failed: str = ""
    confidence: float = 1.0  # 0-1, lower if classification is uncertain

    def to_dict(self) -> dict:
        return {
            "category": self.category.value,
            "subtype": self.subtype.value,
            "first_error_turn": self.first_error_turn,
            "error_message": self.error_message[:500],
            "stderr_snippet": self.stderr_snippet[:500],
            "command_that_failed": self.command_that_failed[:200],
            "confidence": self.confidence,
        }


@dataclass
class TurnRecord:
    """Record of a single agent-environment interaction turn."""
    turn_id: int
    timestamp: str = ""
    # LLM interaction
    llm_input_messages: list = field(default_factory=list)
    llm_output: str = ""
    llm_reasoning: str = ""  # If model has CoT/thinking
    # Command execution
    command: str = ""
    stdout: str = ""
    stderr: str = ""
    exit_code: int = -1
    time_sec: float = 0.0
    # Classification
    stage: str = ""  # GROUNDING / EXECUTION / VALIDATION / RECOVERY
    error_type: Optional[str] = None
    # Token usage
    input_tokens: int = 0
    output_tokens: int = 0

    def to_dict(self) -> dict:
        return {
            "turn_id": self.turn_id,
            "timestamp": self.timestamp,
            "llm_output": self.llm_output[:2000],
            "llm_reasoning": self.llm_reasoning[:1000],
            "command": self.command,
            "stdout": self.stdout[:5000],
            "stderr": self.stderr[:5000],
            "exit_code": self.exit_code,
            "time_sec": self.time_sec,
            "stage": self.stage,
            "error_type": self.error_type,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
        }


@dataclass
class TaskTrace:
    """Complete trace for a single TerminalBench task."""
    task_id: str
    model: str
    timestamp: str = ""
    passed: bool = False
    total_turns: int = 0
    total_time_sec: float = 0.0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    turns: list[TurnRecord] = field(default_factory=list)
    failure_classification: Optional[FailureClassification] = None
    # Harbor metadata
    reward: Optional[float] = None
    test_stdout: str = ""
    test_stderr: str = ""

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "model": self.model,
            "timestamp": self.timestamp,
            "passed": self.passed,
            "total_turns": self.total_turns,
            "total_time_sec": self.total_time_sec,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "turns": [t.to_dict() for t in self.turns],
            "failure_classification": (
                self.failure_classification.to_dict()
                if self.failure_classification
                else None
            ),
            "reward": self.reward,
            "test_stdout": self.test_stdout[:5000],
            "test_stderr": self.test_stderr[:5000],
        }
