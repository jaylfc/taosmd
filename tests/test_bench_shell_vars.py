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
# Heredoc delimiters may contain hyphens (e.g. <<'MY-EOF') and the file may
# end right after the delimiter line with no trailing newline.
_DELIM = r"[A-Za-z_][A-Za-z0-9_-]*"
_REF_BRACE = re.compile(r"\$\{([#!]?)(" + _NAME + r")[^}]*\}")
_REF_PLAIN = re.compile(r"\$(" + _NAME + r")")
_HEREDOC_QUOTED = re.compile(r"<<-?['\"](" + _DELIM + r")['\"].*?\n\1\s*(?:\n|$)", re.S)
_COMMAND_SUB = re.compile(r"\$\([^()]*\)")
_KEYWORD_RE = re.compile(r"\b(local|export|declare|readonly|global|typeset)\b")
_ASSIGN_RE = re.compile(r"\b(" + _NAME + r")=")
_FOR_RE = re.compile(r"\bfor\s+(" + _NAME + r")\s+in\b")
_READ_RE = re.compile(r"\bread\b")
# read options that take a value argument which is not an assigned name.
_READ_OPTIONS_WITH_VALUE = frozenset({"p", "u", "t", "n", "d"})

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
# never assigns. Each entry carries a one-line reason. Intended inputs are
# typically read with a ${VAR:-default} or ${VAR:?} fallback, though a plain
# $VAR read also qualifies; the invariant is that no script assigns them.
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
    """Text scanned for assignments: quoted heredoc bodies and command
    substitutions are removed, since neither assigns a variable in this
    shell (a NAME= inside $(...) runs in a subshell)."""
    text = _HEREDOC_QUOTED.sub("", text)
    text = _strip_command_subs(text)
    return "\n".join(_strip_inline_comment(line) for line in text.splitlines())


def _reference_text(text: str) -> str:
    """Text scanned for variable references. Quoted heredoc bodies are literal
    text and are removed. Command substitutions and backtick substitutions are
    kept, so ${BAR} in FOO=$(git rev-parse ${BAR}) is counted as a reference
    to BAR."""
    text = _HEREDOC_QUOTED.sub("", text)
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
        # Keyword declarations without a literal value: local FOO, export FOO,
        # declare -a FOO, typeset FOO. Record every bare name after any leading
        # option flags, not just the first one.
        for match in _KEYWORD_RE.finditer(line):
            tokens = line[match.end() :].split()
            index = 0
            print_only = False
            while index < len(tokens) and tokens[index].startswith("-") and len(tokens[index]) > 1:
                if "p" in tokens[index][1:]:
                    # -p displays variables (declare -p VAR, export -p, readonly
                    # -p); the names that follow are queried, not assigned.
                    print_only = True
                index += 1
            if print_only:
                continue
            while index < len(tokens):
                token = tokens[index]
                if token[0] in "<>|":
                    break
                if re.fullmatch(_NAME, token):
                    found.add(token)
                index += 1
        for match in _FOR_RE.finditer(line):
            found.add(match.group(1))
        for match in _READ_RE.finditer(line):
            tail = line[match.end() :].split()
            index = 0
            while index < len(tail):
                token = tail[index]
                if token.startswith("-") and len(token) > 1:
                    # Skip the option and, when it (or a combined cluster ending
                    # in one) takes a value argument, that argument (read -p
                    # prompt NAME / read -rp prompt NAME: prompt is the -p
                    # value, not an assigned name).
                    index += 1
                    for option in token[1:]:
                        if option in _READ_OPTIONS_WITH_VALUE:
                            if index < len(tail):
                                index += 1
                            break
                    continue
                if token[0] in "<>|":
                    break
                if re.fullmatch(_NAME, token):
                    found.add(token)
                index += 1
    return found


def _check_script(path: Path) -> tuple[int, list[str], str]:
    proc = subprocess.run(["bash", "-n", str(path)], capture_output=True, text=True)
    text = path.read_text()
    undefined = sorted(
        _references(_reference_text(text))
        - _assignments(_strip(text))
        - SPECIALS
        - set(ENV_INPUTS)
    )
    return proc.returncode, undefined, proc.stderr


_SCRIPTS = sorted(BENCHMARKS.glob("*.sh"))


@pytest.mark.parametrize("script", _SCRIPTS, ids=lambda script: script.name)
def test_bash_n_passes_for_every_benchmark_script(script: Path) -> None:
    rc, _undefined, stderr = _check_script(script)
    assert rc == 0, f"bash -n failed for {script.name}: {stderr}"


@pytest.mark.parametrize("script", _SCRIPTS, ids=lambda script: script.name)
def test_no_undefined_shell_variables(script: Path) -> None:
    _rc, undefined, _stderr = _check_script(script)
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
        text = original.read_text()
        stop_index = next(
            (
                i
                for i, line in enumerate(text.splitlines(keepends=True))
                if re.match(r"^\s*STOP4=", line)
            ),
            None,
        )
        assert stop_index is not None, "STOP4 assignment not found in the real script"
        lines = text.splitlines(keepends=True)
        del lines[stop_index]
        tampered.write_text("".join(lines))

        rc, undefined, _stderr = _check_script(tampered)
        assert rc == 0, "bash -n unexpectedly failed for the tampered copy"
        assert undefined == ["STOP4"], (
            f"expected STOP4 to be the only undefined variable, got {undefined}"
        )


def test_quoted_heredoc_at_eof_without_trailing_newline_is_not_scanned(
    tmp_path: Path,
) -> None:
    """A quoted heredoc with a hyphenated delimiter at EOF and no trailing
    newline must not be scanned: the body is literal text, so a $VAR inside
    it is not a reference and must not be reported undefined (issue 1)."""
    script = tmp_path / "eof_heredoc.sh"
    script.write_text("#!/usr/bin/env bash\n<<'MY-EOF'\necho $NEVER_ASSIGNED_IN_HEREDOC\nMY-EOF")
    rc, undefined, _stderr = _check_script(script)
    assert rc == 0, f"bash -n failed: {_stderr}"
    assert undefined == [], f"expected no undefined variables, got {undefined}"


def test_command_substitution_contents_count_as_references(tmp_path: Path) -> None:
    """${BAR} inside FOO=$(git rev-parse ${BAR}) is a real reference, so BAR
    must be reported undefined when it is never assigned (issue 2)."""
    script = tmp_path / "command_sub.sh"
    script.write_text(
        "#!/usr/bin/env bash\n"
        "FOO=$(git rev-parse ${BAR})\n"
        "echo \"$FOO\"\n"
    )
    rc, undefined, _stderr = _check_script(script)
    assert rc == 0, f"bash -n failed: {_stderr}"
    assert undefined == ["BAR"], f"expected only BAR undefined, got {undefined}"


def test_export_and_local_record_every_bare_name(tmp_path: Path) -> None:
    """export/local/declare followed by several bare names assigns every one
    of them, not just the first (issue 6)."""
    script = tmp_path / "multi_name.sh"
    script.write_text(
        "#!/usr/bin/env bash\n"
        "export ALPHA BETA\n"
        "echo \"$BETA\"\n"
    )
    rc, undefined, _stderr = _check_script(script)
    assert rc == 0, f"bash -n failed: {_stderr}"
    assert undefined == [], f"expected no undefined variables, got {undefined}"


def test_read_prompt_option_value_is_not_recorded_as_a_name(tmp_path: Path) -> None:
    """read -p prompt NAME: prompt is the option's argument, not an assigned
    variable, so only NAME counts as an assignment (issue 6)."""
    script = tmp_path / "read_prompt.sh"
    script.write_text(
        "#!/usr/bin/env bash\n"
        "read -p prompt GREETING\n"
        "echo \"$GREETING\"\n"
        "echo \"$prompt\"\n"
    )
    rc, undefined, _stderr = _check_script(script)
    assert rc == 0, f"bash -n failed: {_stderr}"
    assert undefined == ["prompt"], f"expected only prompt undefined, got {undefined}"


def test_read_combined_options_treat_prompt_value_as_option_argument(tmp_path: Path) -> None:
    """read -rp prompt VAR: prompt is the -p option's argument, not an assigned
    name, so only VAR counts as an assignment (combined short options)."""
    script = tmp_path / "read_combined_prompt.sh"
    script.write_text(
        "#!/usr/bin/env bash\n"
        "read -rp prompt VAR\n"
        "echo \"$VAR\"\n"
        "echo \"$prompt\"\n"
    )
    rc, undefined, _stderr = _check_script(script)
    assert rc == 0, f"bash -n failed: {_stderr}"
    assert undefined == ["prompt"], f"expected only prompt undefined, got {undefined}"


def test_declare_p_does_not_record_named_variable_as_assigned(tmp_path: Path) -> None:
    """declare -p VAR displays VAR; it does not assign it, so VAR must be
    reported undefined when never assigned elsewhere (issue 7)."""
    script = tmp_path / "declare_p.sh"
    script.write_text(
        "#!/usr/bin/env bash\n"
        "declare -p VAR\n"
        "echo \"$VAR\"\n"
    )
    rc, undefined, _stderr = _check_script(script)
    assert rc == 0, f"bash -n failed: {_stderr}"
    assert undefined == ["VAR"], f"expected only VAR undefined, got {undefined}"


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
