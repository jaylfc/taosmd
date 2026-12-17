Benchmark screen tools (tsk-7xtmej):

- Both runners refuse a `--question-ids` file that lists the same id twice, naming the id.
- `e059_screen_ids.py` rejects an `--n` smaller than the sum of the per-stratum minimums.
- `--question-ids` help text says it bypasses `--limit`, `--per-conv-limit` and the LoCoMo category filter; a LoCoMo id outside the `--conversations` slice is reported as such.
- The OpenAI reader records only the sampling keys that are set; a run with none set keeps its old provenance shape.
