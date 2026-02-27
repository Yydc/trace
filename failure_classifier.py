"""
Rule-based Failure Classifier for TerminalBench traces.

Classifies each failed task into the same taxonomy used in the GPT/Claude
failure analysis, enabling direct cross-family comparison.

Classification priority: we scan stderr/stdout of ALL turns and classify
based on the FIRST significant error encountered (matching the paper's methodology).
"""

import re
from typing import Optional

try:
    from taxonomy import (
        FailureCategory,
        FailureSubtype,
        FailureClassification,
        TaskTrace,
        TurnRecord,
        SUBTYPE_TO_CATEGORY,
    )
except ImportError:
    from .taxonomy import (
        FailureCategory,
        FailureSubtype,
        FailureClassification,
        TaskTrace,
        TurnRecord,
        SUBTYPE_TO_CATEGORY,
    )


class FailureClassifier:
    """Classify TerminalBench task failures into the standardized taxonomy."""

    # ── Invocation patterns ──────────────────────────────────────────
    INVOCATION_PATTERNS = [
        # Command not found
        (
            FailureSubtype.COMMAND_NOT_FOUND,
            [
                r"command not found",
                r"not found: (\w+)",
                r"No such file or directory.*(?:bin|usr)",
                r"(\w+): not found",
                r"bash: (\w+): command not found",
                r"sh: (?:\d+: )?(\w+): not found",
                r"zsh: command not found",
            ],
        ),
        # Executable not found
        (
            FailureSubtype.EXECUTABLE_NOT_FOUND,
            [
                r"cannot execute binary file",
                r"Exec format error",
                r"Permission denied.*(?:cannot|unable).*execute",
                r"is not recognized as.*command",
                r"cannot find.*executable",
            ],
        ),
        # Unknown option
        (
            FailureSubtype.UNKNOWN_OPTION,
            [
                r"unknown option",
                r"unrecognized option",
                r"invalid option",
                r"illegal option",
                r"unrecognized command[- ]line option",
                r"bad option",
            ],
        ),
        # Wrong interpreter
        (
            FailureSubtype.WRONG_INTERPRETER,
            [
                r"bad interpreter",
                r"no such interpreter",
                r"cannot run.*interpreter",
                r"env:.*No such file",
            ],
        ),
        # Shell syntax error
        (
            FailureSubtype.SHELL_SYNTAX_ERROR,
            [
                r"syntax error near unexpected token",
                r"syntax error: unexpected",
                r"unexpected EOF while looking for",
                r"unterminated.*string",
                r"unexpected end of file",
                r"bash:.*syntax error",
                r"sh:.*syntax error",
            ],
        ),
    ]

    # ── Filesystem patterns ──────────────────────────────────────────
    FILESYSTEM_PATTERNS = [
        (
            FailureSubtype.FILE_NOT_FOUND,
            [
                r"No such file or directory",
                r"FileNotFoundError",
                r"ENOENT",
                r"cannot stat.*No such file",
                r"can't open.*No such file",
                r"cannot open.*No such file",
                r"IOError.*No such file",
            ],
        ),
        (
            FailureSubtype.DIR_NOT_FOUND,
            [
                r"Not a directory",
                r"ENOTDIR",
                r"cannot access.*directory",
                r"cd:.*No such file or directory",
            ],
        ),
        (
            FailureSubtype.PERMISSION_DENIED,
            [
                r"Permission denied",
                r"EACCES",
                r"Operation not permitted",
                r"EPERM",
            ],
        ),
    ]

    # ── REPL patterns ────────────────────────────────────────────────
    REPL_PATTERNS = [
        (
            FailureSubtype.MODULE_NOT_FOUND,
            [
                r"ModuleNotFoundError",
                r"ImportError.*No module named",
                r"cannot find module",
                r"Module not found",
                r"require\(\).*cannot find",
                r"Error: Cannot find module",
                r"ModuleNotFoundError: No module named",
                r"no module named",
            ],
        ),
        (
            FailureSubtype.SCRIPT_SYNTAX_ERRORS,
            [
                r"SyntaxError:",
                r"IndentationError:",
                r"TabError:",
                r"SyntaxError: invalid syntax",
                r"SyntaxError: unexpected EOF",
                r"ParseError",
                r"Unexpected token",
                r"SyntaxError: Unexpected",
            ],
        ),
        (
            FailureSubtype.UNDEFINED_SYMBOLS,
            [
                r"NameError: name.*is not defined",
                r"ReferenceError:.*is not defined",
                r"TypeError:.*is not a function",
                r"AttributeError:.*has no attribute",
                r"undefined reference to",
                r"UndefinedError",
                r"UnboundLocalError",
            ],
        ),
    ]

    # ── Runtime patterns ─────────────────────────────────────────────
    RUNTIME_PATTERNS = [
        (
            FailureSubtype.SEGMENTATION_FAULT,
            [
                r"Segmentation fault",
                r"SIGSEGV",
                r"segfault",
                r"core dumped",
                r"signal 11",
            ],
        ),
        (
            FailureSubtype.APP_FAILURE,
            [
                r"Traceback \(most recent call last\)",
                r"Error:.*(?:failed|error|exception)",
                r"FATAL",
                r"panic:",
                r"RuntimeError:",
                r"ValueError:",
                r"KeyError:",
                r"IndexError:",
                r"TypeError:.*argument",
                r"OSError:",
                r"IOError:",
                r"Exception:",
                r"java\.lang\.\w+Exception",
                r"Error: ENOENT",  # Node.js runtime errors
            ],
        ),
    ]

    # ── Network patterns ─────────────────────────────────────────────
    NETWORK_PATTERNS = [
        (
            FailureSubtype.HTTP_404,
            [
                r"404 Not Found",
                r"HTTP.*404",
                r"error 404",
                r"status code 404",
            ],
        ),
        (
            FailureSubtype.CONNECTION_REFUSED,
            [
                r"Connection refused",
                r"ECONNREFUSED",
                r"connect ECONNREFUSED",
            ],
        ),
        (
            FailureSubtype.DNS_RESOLUTION_FAILED,
            [
                r"Could not resolve host",
                r"Name or service not known",
                r"NXDOMAIN",
                r"getaddrinfo.*failed",
                r"EAI_NONAME",
            ],
        ),
    ]

    # ── Testing patterns ─────────────────────────────────────────────
    TESTING_PATTERNS = [
        (
            FailureSubtype.ASSERT_ERROR,
            [
                r"AssertionError",
                r"assert.*failed",
                r"assertion.*fail",
                r"FAIL:.*test",
                r"FAILED.*assert",
            ],
        ),
        (
            FailureSubtype.TEST_FAILURE,
            [
                r"FAILED.*test",
                r"tests? failed",
                r"test.*FAIL",
                r"\d+ failed",
                r"pytest.*FAILED",
                r"FAIL\s+test",
            ],
        ),
    ]

    # ── Toolchain patterns ───────────────────────────────────────────
    TOOLCHAIN_PATTERNS = [
        (
            FailureSubtype.COMPILATION_ERROR,
            [
                r"error:.*compilation",
                r"compile error",
                r"g\+\+.*error:",
                r"gcc.*error:",
                r"rustc.*error",
                r"javac.*error",
                r"error\[E\d+\]",  # Rust errors
                r"fatal error:",
                r"error: ld returned",
            ],
        ),
        (
            FailureSubtype.LINKER_ERROR,
            [
                r"undefined reference",
                r"ld:.*error",
                r"linker.*error",
                r"cannot find -l",
                r"ld returned \d+ exit status",
            ],
        ),
    ]

    # ── Data patterns ────────────────────────────────────────────────
    DATA_PATTERNS = [
        (
            FailureSubtype.INVALID_FORMAT,
            [
                r"json\.decoder\.JSONDecodeError",
                r"Invalid JSON",
                r"yaml.*error",
                r"XML.*parsing error",
                r"malformed",
                r"UnicodeDecodeError",
            ],
        ),
        (
            FailureSubtype.EMPTY_CONTENT,
            [
                r"empty response",
                r"no output",
                r"empty file",
                r"zero bytes",
            ],
        ),
    ]

    # Classification order: most specific first
    ALL_PATTERN_GROUPS = [
        # Check these first (more specific)
        ("network", NETWORK_PATTERNS),
        ("testing", TESTING_PATTERNS),
        ("toolchain", TOOLCHAIN_PATTERNS),
        ("repl", REPL_PATTERNS),
        ("filesystem", FILESYSTEM_PATTERNS),
        ("invocation", INVOCATION_PATTERNS),
        ("runtime", RUNTIME_PATTERNS),
        ("data", DATA_PATTERNS),
    ]

    @classmethod
    def classify_turn(cls, turn: TurnRecord) -> Optional[FailureSubtype]:
        """Classify a single turn's error, if any."""
        if turn.exit_code == 0:
            return None

        combined = f"{turn.stderr}\n{turn.stdout}"
        if not combined.strip():
            return None

        for _group_name, patterns in cls.ALL_PATTERN_GROUPS:
            for subtype, regexes in patterns:
                for regex in regexes:
                    if re.search(regex, combined, re.IGNORECASE):
                        return subtype

        # Non-zero exit but no recognized pattern
        if turn.exit_code != 0 and turn.exit_code != -1:
            return FailureSubtype.NON_ZERO_EXIT_CODE

        return None

    @classmethod
    def classify_stage(cls, turn: TurnRecord) -> str:
        """Classify what stage this turn represents in the execution pipeline."""
        cmd = turn.command.strip().lower() if turn.command else ""

        # Grounding: environment checks and dependency installation
        grounding_patterns = [
            r"^which\b", r"^command\s+-v", r"^type\b",
            r"^apt[- ]get\b", r"^apt\b", r"^pip\b", r"^pip3\b",
            r"^npm\s+install", r"^yarn\s+add", r"^cargo\s+install",
            r"^brew\s+install", r"^conda\s+install",
            r"^uv\s+(pip|tool)\s+install",
            r"^dpkg\b", r"^yum\b", r"^pacman\b",
            r"^curl.*install", r"^wget.*install",
            r"python.*-m\s+pip\s+install",
            r"^ls\b", r"^pwd\b", r"^cat\b.*requirements",
            r"^find\b.*-name",
        ]
        for pat in grounding_patterns:
            if re.search(pat, cmd):
                return "GROUNDING"

        # Validation: testing and verification
        validation_patterns = [
            r"^pytest\b", r"^python.*-m\s+pytest",
            r"^python.*test", r"^npm\s+test", r"^cargo\s+test",
            r"^make\s+test", r"^go\s+test",
            r"^curl\b.*localhost", r"^wget\b.*localhost",
            r"echo\s+\$\?",
            r"^diff\b", r"^md5sum\b", r"^sha256sum\b",
            r"^assert\b", r"^test\b",
        ]
        for pat in validation_patterns:
            if re.search(pat, cmd):
                return "VALIDATION"

        # Recovery: retrying after an error
        # (This is set by the agent logic, not detectable from command alone)

        # Default: execution
        return "EXECUTION"

    @classmethod
    def classify_task(cls, trace: TaskTrace) -> FailureClassification:
        """
        Classify the overall failure mode of a task.
        
        Strategy: find the FIRST unrecoverable error in the trace.
        An error is "unrecoverable" if:
        1. It's the last error before the task ended, OR
        2. It was repeated without being fixed
        """
        if trace.passed:
            return FailureClassification(
                category=FailureCategory.NONE,
                subtype=FailureSubtype.NONE,
            )

        # Find all error turns
        error_turns = []
        for turn in trace.turns:
            subtype = cls.classify_turn(turn)
            if subtype is not None:
                error_turns.append((turn, subtype))

        if not error_turns:
            # Task failed but no classifiable error in commands
            # Check test output
            test_combined = f"{trace.test_stdout}\n{trace.test_stderr}"
            for _group_name, patterns in cls.ALL_PATTERN_GROUPS:
                for subtype, regexes in patterns:
                    for regex in regexes:
                        if re.search(regex, test_combined, re.IGNORECASE):
                            return FailureClassification(
                                category=SUBTYPE_TO_CATEGORY[subtype],
                                subtype=subtype,
                                first_error_turn=None,
                                error_message=test_combined[:500],
                                stderr_snippet=trace.test_stderr[:500],
                                command_that_failed="[test phase]",
                            )

            return FailureClassification(
                category=FailureCategory.OTHER,
                subtype=FailureSubtype.OTHER_FAILURES,
                error_message="Task failed but no classifiable error pattern found",
            )

        # Use the LAST error as the "fatal" one (it's what ultimately caused failure)
        # But also record the first error for analysis
        last_error_turn, last_subtype = error_turns[-1]
        first_error_turn, first_subtype = error_turns[0]

        return FailureClassification(
            category=SUBTYPE_TO_CATEGORY[last_subtype],
            subtype=last_subtype,
            first_error_turn=first_error_turn.turn_id,
            error_message=f"{last_error_turn.stderr[:300]}\n{last_error_turn.stdout[:200]}",
            stderr_snippet=last_error_turn.stderr[:500],
            command_that_failed=last_error_turn.command,
            confidence=0.9 if len(error_turns) == 1 else 0.7,
        )

    @classmethod
    def classify_and_annotate(cls, trace: TaskTrace) -> TaskTrace:
        """Classify the task failure and annotate each turn with stage info."""
        # Annotate each turn
        for turn in trace.turns:
            turn.stage = cls.classify_stage(turn)
            subtype = cls.classify_turn(turn)
            if subtype:
                turn.error_type = subtype.value

        # Classify overall task
        trace.failure_classification = cls.classify_task(trace)
        return trace
