"""Instrumentation overhead, provenance storage, and dependency-graph statistics (no model calls).
1. Overhead: wall time of full lifecycles with a symbolic reader (no network), uninstrumented (S0) vs graph-recording repair arms, and
   per-edge bookkeeping cost. Reported per episode and per formation.
2. Graph statistics per setting: maximum derivation depth, fan-in and fan-out of the G* graph (including re-derived states), number of
   derived formations, and public multi-hop path lengths.
Output: analysis/review/instrumentation_overhead.csv, analysis/review/graph_stats.csv"""
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from generator import generate_base  # noqa: E402
from lifecycle import Condition, Episode, trusting_reader  # noqa: E402

REV = ROOT / "analysis" / "review"
REV.mkdir(parents=True, exist_ok=True)
# ---------------------------------------------------------------- overhead
eps = [json.loads((ROOT / "data" / "depth_episodes" / f"ep{s:04d}_D5_low.json").read_text()) for s in range(50)]
rows = []
for name, cond in [("no graph, no repair (S0)", dict(strategy="S0")), ("record G* and repair (oracle)", dict(strategy="S4G", prov="oracle")),
                   ("record value-agreement edges", dict(strategy="S4G", prov="value")), ("record certificate edges", dict(strategy="S4G", prov="cert"))]:
    times, forms, edges = [], 0, 0
    for rep in range(5):
        t0 = time.perf_counter()
        for ep in eps:
            E = Episode(ep, Condition("low", "spread", True, 20, k=2, **cond), trusting_reader)
            E.run()
            if rep == 0:
                der = [m for m in E.mems.values() if m.kind == "derived"]
                forms += len(der)
                edges += sum(len(m.obs_parents) for m in der)
        times.append((time.perf_counter() - t0) / len(eps))
    rows.append({"arm": name, "ms_per_episode_median": 1000 * statistics.median(times), "ms_per_episode_min": 1000 * min(times),
                 "formations_per_episode": forms / len(eps), "edges_per_episode": edges / len(eps),
                 "edge_bytes_per_episode": edges / len(eps) * len(json.dumps("D01")) if edges else 0})
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(REV / "instrumentation_overhead.csv", index=False)

# ---------------------------------------------------------------- graph stats from logged closed-loop oracle arms
stats = []


def graph_of(recs):
    form = {r["derived_mem_id"]: r for r in recs if r.get("derived_mem_id")}
    kids = defaultdict(set)
    depth = {}

    def dep(x):
        if x in depth:
            return depth[x]
        depth[x] = 1 + max([dep(p) for p in form[x]["true_parents"] if p in form], default=0)
        return depth[x]
    for x, r in form.items():
        for p in r["true_parents"]:
            kids[p].add(x)
    return form, kids, {x: dep(x) for x in form}


for family, glob_root in [("depth", "v05_depth_{r}"), ("nonunate", "v05_nonunate_{r}"), ("wide", "v05_wide_{r}")]:
    for reader in ["luna_api", "deepseek"]:
        f = ROOT / "runs" / "raw" / glob_root.format(r=reader) / "oracle.jsonl"
        if not f.exists():
            continue
        G = defaultdict(list)
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            if not r.get("audit_event"):
                G[(r["episode_id"], r.get("depth"))].append(r)
        depths, fanin, fanout, nform = [], [], [], []
        for key, recs in G.items():
            form, kids, dp = graph_of(recs)
            depths.append(max(dp.values(), default=0))
            fanin += [len(r["true_parents"]) for r in form.values()]
            fanout += [len(v) for v in kids.values()]
            nform.append(len(form))
        stats.append({"setting": family, "reader": reader, "max_depth": max(depths), "max_fan_in": max(fanin), "mean_fan_in": sum(fanin) / len(fanin),
                      "max_fan_out": max(fanout), "mean_fan_out": sum(fanout) / len(fanout), "mean_formations_per_cell": sum(nform) / len(nform)})
for split in ["mh_6k", "mh_32k"]:
    for order in ["original", "reversed"]:
        units = json.loads((ROOT / "data" / "public" / "layerb_units" / f"units_{split}_{order}.json").read_text(encoding="utf-8"))
        hops = [len(u["final_path"]) for u in units]
        stats.append({"setting": f"public {split} {order}", "reader": "-", "max_depth": max(hops) - 1, "max_fan_in": max(hops) - 1,
                      "mean_fan_in": sum(h - 1 for h in hops) / len(hops), "max_fan_out": None, "mean_fan_out": None, "mean_formations_per_cell": None})
pd.DataFrame(stats).to_csv(REV / "graph_stats.csv", index=False)
print(pd.DataFrame(stats).round(2).to_string())
