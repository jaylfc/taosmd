### Fixed
- `benchmarks/longmemeval_rescore.py`: an empty provenance block `{}` in an existing rejudge output now correctly triggers a malformed rejudge error instead of silently skipping protocol/prompt/model/digest checks, preventing verdicts from different protocols sharing one file.
- Every entry in the rejudge block is now validated up front (must be a dict with a non-empty `provenance`), preventing malformed entries from being silently selected during resume.
