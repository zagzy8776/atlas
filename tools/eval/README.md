Atlas Eval
==========
Create eval set: python tools/eval/gen_eval.py eval.json
Run: python tools/eval/atlas_eval.py eval.json

Metrics to track:
- correct, answered, abstained, confident_wrong
- By category: factual, arithmetic, unanswerable, long-context
