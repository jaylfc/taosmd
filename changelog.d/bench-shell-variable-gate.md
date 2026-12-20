### Added

CI: shell-variable gate for benchmarks/*.sh (tests/test_bench_shell_vars.py).
Runs bash -n over every script and fails on any variable referenced but never
assigned in the same file, unless it is a shell parameter or special variable,
is introduced by export/read/for/local/declare, or is a declared environment
input with a one-line reason. Catches silently dropped assignments such as the
STOP4 definition in benchmarks/promptx_chain.sh (dropped by PRs #899 and
#906, each time by rewriting the neighbouring block).
