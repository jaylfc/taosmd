### Documentation

- AGENTS.md now names granite4.1:8b as the reader in the shipped `factual-recall` generator profile at the 12 GB and 8 GB tiers (54.8 / 60.4 on the LongMemEval oracle set under the strict Qwen and llama3.1:8b judges), matching README.md and `taosmd/generator_profiles.py`. AGENTS.md still named the earlier gemma4:12b pick, so an agent following it would pull a different model from the one the profile actually resolves to. The two models score within noise of each other (gemma4:12b measured 53.8 / 61.4). Documentation only: no code or default changed.
