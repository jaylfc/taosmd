### Fixed
- benchmarks/longmemeval_runner: answer, reasoning_tokens and schema_version are appended after the existing result-row keys instead of being inserted mid-row, so pre-existing fields keep their order; row key order is tested.
- tests/test_longmemeval_answer_rows: load openai_reader via importlib inside the test that uses it instead of at module import; pin SCHEMA_VERSION == 2 and pin, through the rescore row gate, that rows with no schema_version are refused (exit 2), not treated as schema 1.
