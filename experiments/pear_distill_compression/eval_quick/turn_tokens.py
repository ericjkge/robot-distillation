"""On an eval pod: one row per recorded turn (episode, turn, generated tokens by the model's tokenizer) and one per
finished episode (success), from PEAR's turn records and val_dumps of every attempt of a model's quick evaluation.
usage: python turn_tokens.py <model name> <tokenizer dir> > <name>.json"""
import glob, json, sys
from transformers import AutoTokenizer
name, tok = sys.argv[1], AutoTokenizer.from_pretrained(sys.argv[2])
root = f"/workspace/eval/libero/{name}"
key = lambda e: f"{e['suite']}/{e['task_id']}/{e['trial_id']}"
turns = [json.loads(l) for f in glob.glob(f"{root}/attempt-*/sim/turns_*.jsonl") for l in open(f) if l.strip()]
eps = [json.loads(l) for f in glob.glob(f"{root}/attempt-*/val_dumps/*.jsonl") for l in open(f) if l.strip()]
json.dump({"turns": [[key(t["env"]), t["turn"], len(tok.encode(t["text"])), t["time"]] for t in turns],
           "episodes": {key(e["extra_fields"]["episode"]["env"]): e["score"] > 0 for e in eps}}, sys.stdout)
