LoCoMo rescore judges now decode greedily (tsk-j7y4kc):

- `locomo_rescore.py`, `locomo_rescore_resume.py` and `locomo_rescore_streaming.py` send Ollama `options` with `temperature` 0. Before, they sent no options, so the judge sampled at its model default (0.7 for qwen3:4b-instruct-2507, 0.8 for llama3.1:8b) and the same prompt could flip between YES and NO across calls. The inline judge in `locomo_runner.py` and the LongMemEval judge were already at temperature 0. LoCoMo scores produced by these scripts before this change carry that sampling noise.
