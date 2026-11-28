#!/usr/bin/env python3
import json, sys
path = sys.argv[1] if len(sys.argv)>1 else 'eval_mini.json'
try:
  data = json.load(open(path))
  stats = {'total': len(data), 'unanswerable': 0, 'factual': 0, 'arithmetic': 0, 'correct': 0, 'answered': 0, 'abstained': 0, 'confident_wrong': 0}
  for x in data:
    c = x.get('category','')
    if c == 'factual': stats['factual']+=1
    if c == 'arithmetic': stats['arithmetic']+=1
    if x.get('unanswerable'): stats['unanswerable']+=1
  print(json.dumps(stats, indent=2))
except Exception as e:
  print('err')
