#!/usr/bin/env python3
import json, sys
questions = [
  "What is 2+2?",
  "What is the capital of France?",
  "What is the result of 15*3?",
  "Who wrote Moby Dick?",
  "Is the moon made of cheese?"
]
data = []
for q in questions:
  data.append({"question": q, "category": "mixed", "expected": None, "unanswerable": q.lower().startswith("is the moon")})
open(sys.argv[1] if len(sys.argv)>1 else 'eval_mini.json', 'w').write(json.dumps(data, indent=2))
print('ok')
