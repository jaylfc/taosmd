"""CI gate for shell variables in benchmarks/*.sh.

Shell twin of the deleted-symbols gate: for every benchmarks/*.sh this
(1) runs bash -n (syntax check) and (2) fails when any $VAR / ${VAR}
reference is never assigned in the same file, is not a shell parameter or
special variable, and is not a declared environment input.

The check is static: it never executes the scripts.

Red/green coverage:

* RED: a copy of benchmarks/promptx_chain.sh with the STOP4 assignment
  removed (mirroring how PRs #899 and #906 dropped it while rewriting the
  neighbouring block) must make the gate fail, naming STOP4 -- see
  TestDeletedStop4Assignment. The real file is never touched.
* GREEN: the parametrized checks below pass against the real benchmarks/
  tree, so a silently dropped assignment turns a plain pytest run red as
  well as CI.
"""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCHMARKS = REPO_ROOT / "benchmarks"

_NAME = r"[A-Za-z_][A-Za-z0-9_]*"
_REF_BRACE = re.compile(r"\$\{([#!]?)(" + _NAME + r")[^}]*\}")
_REF_PLAIN = re.compile(r"\$(" + _NAME + r")")
_HEREDOC_QUOTED = re.compile(r"<<-?['\"](" + _NAME + r")['\"].*?\n\1\s*\n", re.S)
_COMMAND_SUB = re.compile(r"\$\([^()]*\)")
_KEYWORD_RE = re.compile(r"\b(local|export|declare|readonly|global|typeset)\b")
_ASSIGN_RE = re.compile(r"\b(" + _NAME + r")=")
_FOR_RE = re.compile(r"\bfor\s+(" + _NAME + r")\s+in\b")
_READ_RE = re.compile(r"\bread\b")

# Shell parameters and special variables: never flagged as undefined.
SPECIALS = (
    {"_", "PIPESTATUS"}
    | {c for c in "#*@?$-"}
    | {str(d) for d in range(10)}
    | {
        "RANDOM",
        "LINENO",
        "IFS",
        "PATH",
        "PWD",
        "OLDPWD",
        "SHELL",
        "UID",
        "EUID",
        "SECONDS",
        "REPLY",
        "FUNCNAME",
        "BASH_SOURCE",
        "OSTYPE",
        "SHELLOPTS",
        "BASHPID",
        "HOSTNAME",
        "PPID",
        "BASH",
    }
)

# Environment inputs: names read from the environment that the script itself
# never assigns. Each entry carries a one-line reason. The ${VAR:-default}
# and ${VAR:?} forms are the signs of an intended input; every name below is
# referenced in one of those forms in at least one script.
ENV_INPUTS: dict[str, str] = {
    "HOME": "standard login variable holding the user's home directory, used only as a default path component",
    "LOCOMO_DATASET": "LoCoMo dataset path injected from the environment with a shipped default",
    "QUEUE_GPU_CLAIM_MSG": "required GPU-claim identifier injected from the environment (documented in the queue_oct2026.sh header)",
    "QUEUE_ALLOW_PULL": "opt-in flag injected from the environment that permits the G1 ollama pull",
}


def _strip_command_subs(text: str) -> str:
    """Remove $(...) command substitutions so command names are not read as
    variable references. Iterated to crudely handle one level of nesting."""
    previous = None
    while previous != text:
        previous = text
        text = _COMMAND_SUB.sub("", text)
    return text


def _strip_inline_comment(line: str) -> str:
    """Remove everything from the first unquoted '#' to end of line.

    '#' inside single or double quotes is not a comment; an escaped character
    inside double quotes does not toggle the quoting state; '#' that is part
    that does not start a word (as in ${VAR##pat} or $#) is not a comment either.
    """
    in_single = False
    in_double = False
    index = 0
    while index < len(line):
        char = line[index]
        if in_single:
            if char == "'":
                in_single = False
        elif in_double:
            if char == "\\":
                index += 1
            elif char == '"':
                in_double = False
        else:
            if char == "'":
                in_single = True
            elif char == '"':
                in_double = True
            elif char == "#":
                # bash starts a comment only at the beginning of a word, so
                # '#' inside ${VAR#pat}, ${VAR##pat} or $# is not a comment.
                if index == 0 or line[index - 1] in " \t;&|()<>":
                    return line[:index]
        index += 1
    return line


def _strip(text: str) -> str:
    text = _HEREDOC_QUOTED.sub("", text)
    text = _strip_command_subs(text)
    return "\n".join(_strip_inline_comment(line) for line in text.splitlines())


def _references(text: str) -> set[str]:
    found: set[str] = set()
    for match in _REF_BRACE.finditer(text):
        found.add(match.group(2))
    for match in _REF_PLAIN.finditer(text):
        found.add(match.group(1))
    return found - SPECIALS


def _assignments(text: str) -> set[str]:
    found: set[str] = set()
    for line in text.splitlines():
        # Plain NAME= assignments anywhere in the line, so assignments that
        # follow then/do/else on the same line are recorded, as are keyword
        # declarations that carry a literal value (local FOO=, typeset FOO=).
        for match in _ASSIGN_RE.finditer(line):
            found.add(match.group(1))
        # Keyword declarations without a literal value: local FOO, export FOO,
        # declare -a FOO, typeset FOO. Record the first bare name after any
        # leading option flags.
        for match in _KEYWORD_RE.finditer(line):
            tokens = line[match.end() :].split()
            index = 0
            while index < len(tokens) and tokens[index].startswith("-") and len(tokens[index]) > 1:
                index += 1
            if index < len(tokens) and re.fullmatch(_NAME, tokens[index]):
                found.add(tokens[index])
        for match in _FOR_RE.finditer(line):
            found.add(match.group(1))
        for match in _READ_RE.finditer(line):
            tail = line[match.end() :].split()
            index = 0
            while index < len(tail) and tail[index].startswith("-") and len(tail[index]) > 1:
                index += 1
            while index < len(tail):
                token = tail[index]
                if token[0] in "<>|":
                    break
                if re.fullmatch(_NAME, token):
                    found.add(token)
                index += 1
    return found


def _check_script(path: Path) -> tuple[int, list[str]]:
    proc = subprocess.run(["bash", "-n", str(path)], capture_output=True, text=True)
    text = _strip(path.read_text())
    undefined = sorted(
        _references(text) - _assignments(text) - SPECIALS - set(ENV_INPUTS)
    )
    return proc.returncode, undefined


_SCRIPTS = sorted(BENCHMARKS.glob("*.sh"))


@pytest.mark.parametrize("script", _SCRIPTS, ids=lambda script: script.name)
def test_bash_n_passes_for_every_benchmark_script(script: Path) -> None:
    rc, _undefined = _check_script(script)
    assert rc == 0, f"bash -n failed for {script.name}"


@pytest.mark.parametrize("script", _SCRIPTS, ids=lambda script: script.name)
def test_no_undefined_shell_variables(script: Path) -> None:
    _rc, undefined = _check_script(script)
    assert not undefined, (
        f"{script.name}: {len(undefined)} variable(s) referenced but never "
        "assigned in the file, and not shell parameters, special variables, "
        "or declared environment inputs: "
        + ", ".join(sorted(undefined))
        + "\nFix: assign the variable in the script (plain assignment, or "
        "export/read/for/local/declare), or add it to ENV_INPUTS with a "
        "one-line reason if it is an intended environment input."
    )


class TestDeletedStop4Assignment:
    """Red direction for the STOP4 regression (PRs #899 and #906)."""

    def test_deleted_stop4_assignment_is_caught(self, tmp_path: Path) -> None:
        """A copy of promptx_chain.sh without the STOP4 assignment fails red.

        The real benchmarks/promptx_chain.sh is never edited; the copy lives
        in tmp_path. Removing an assignment is still syntactically valid
        bash, so bash -n passes and only the variable check must fire.
        """
        original = BENCHMARKS / "promptx_chain.sh"
        tampered = tmp_path / "promptx_chain.sh"
        stop_line = "STOP4=$'\\nQuestion:|||\\n\\n'\n"
        text = original.read_text()
        assert stop_line in text, "STOP4 assignment not found in the real script"
        tampered.write_text(text.replace(stop_line, "", 1))

        rc, undefined = _check_script(tampered)
        assert rc == 0, "bash -n unexpectedly failed for the tampered copy"
        assert undefined == ["STOP4"], f"expected STOP4 to be the only undefined variable, got {undefined}"


class TestHashInsideExpansion:
    """'#' inside ${...} is an expansion operator, not a comment start.

    bash starts a comment only at the beginning of a word, so an unquoted
    ${SRC##*/} must keep SRC as a reference. Cutting the line there would let
    a deleted SRC assignment pass the gate.
    """

    @pytest.mark.parametrize(
        "line, name",
        [
            ("BASE=${SRC##*/}", "SRC"),
            ("x=${REQUIRED#*}", "REQUIRED"),
            ("echo ${PATHV%%#*} done", "PATHV"),
        ],
    )
    def test_unquoted_hash_operator_keeps_reference(self, line: str, name: str) -> None:
        assert name in _references(_strip(line + "\n"))

    def test_word_start_hash_is_still_a_comment(self) -> None:
        assert _strip("echo hi # $GONE\n").strip() == "echo hi"
        assert _strip("x=1;# $GONE\n").strip() == "x=1;"


def test_benchmark_scripts_exist() -> None:
    """The parametrized gate must not silently collect zero scripts."""
    assert BENCHMARKS.is_dir(), f"{BENCHMARKS} is missing"
    assert _SCRIPTS, f"no *.sh scripts found under {BENCHMARKS}"
