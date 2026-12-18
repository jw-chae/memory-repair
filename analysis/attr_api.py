"""Same-input re-attribution through a direct API (replaces the Codex-CLI second attributor).
Inputs: runs/attr_inputs_depth.jsonl (exact attributor prompts of all depth-sweep formations). The prompt is byte-identical to
the one the frozen deepseek-flash attributor received; no wrapper text is added.
usage: python analysis/attr_api.py --attributor luna_api [--limit N] [--workers W]"""
import argparse
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from attributor import make_attributor  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--attributor", default="luna_api")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--workers", type=int, default=16)
a = ap.parse_args()
_, A = make_attributor(a.attributor)
prompts = {}
for line in open(ROOT / "runs" / "attr_inputs_depth.jsonl", encoding="utf-8"):
    r = json.loads(line)
    prompts[(r["system"], r["user"])] = 1
todo = sorted(prompts)
random.Random(0).shuffle(todo)
if a.limit:
    todo = todo[:a.limit]
status = {}
with ThreadPoolExecutor(a.workers) as ex:
    futs = [ex.submit(A.ask, s, u) for s, u in todo]
    for i, f in enumerate(as_completed(futs)):
        st = f.result()["status"]
        status[st] = status.get(st, 0) + 1
        if (i + 1) % 200 == 0:
            print(i + 1, status, flush=True)
print(a.attributor, "done", len(todo), status, flush=True)
