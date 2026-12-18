"""Decomposes each attributor's edges relative to value-agreement support (NO API calls): recall of value-agreeing G* edges,
recall of non-agreeing G* edges, false edges per node, Jaccard with value-agreement support. Depth sweep, both readers' runs.
Requires runs/attr_inputs_depth.jsonl (analysis/replay_capture.py) and runs/cache_attr_luna_api.jsonl (analysis/attr_api.py).
Output: analysis/review/attr_edge_decomposition.csv"""
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "analysis"))
from generator import claimed_value  # noqa: E402
from attributor import make_attributor  # noqa: E402
from layerb import PROMPT_VERSION  # noqa: E402

SIGN = {"and": (1, 1), "or": (1, 1), "and_not": (1, -1), "not_and": (-1, 1)}
_, B = make_attributor("luna_api")
inp = {}
for line in open(ROOT / "runs" / "attr_inputs_depth.jsonl", encoding="utf-8"):
    r = json.loads(line)
    inp[(r["reader"], r["episode_id"], r["depth"], r["derived_mem_id"])] = r
rows = []
for reader in ["luna_api", "deepseek"]:
    c = defaultdict(float)
    G = defaultdict(list)
    for line in open(ROOT / "runs" / "raw" / f"v04_depth_{reader}" / "calls.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if "true_parents" in r and "prov=llm" in r["condition"]:
            G[(r["episode_id"], r["depth"])].append(r)
    for (eid, D), recs in G.items():
        ep = json.loads((ROOT / "data" / "depth_episodes" / f"{eid}_D{D}_low.json").read_text())
        nodes = {n["node_id"]: n for n in ep["l1"] + ep["l2"]}
        roots = {x["root_id"]: x for x in ep["roots"]}
        bad, arr = set(ep["error_sets"]["low"]), ep["schedules"]["spread"]
        form = {r["derived_mem_id"]: r for r in recs if r.get("derived_mem_id") and r.get("attr_status") != "unresolved"}
        yv = {x: r["parsed_answer"] == "YES" for x, r in form.items()}

        def held(rid, t):
            return roots[rid]["true_value"] if arr[rid] + 20 <= t else claimed_value(roots[rid], rid in bad)
        for x, r in form.items():
            n, t, tp = nodes[r["node_id"]], r["time_step"], set(r["true_parents"])
            if n["level"] == 1:
                lit = {l["root_id"]: held(l["root_id"], t) == l["trigger_value"] for l in n["literals"]}
                val = {p for p in tp if p not in lit or lit[p] == yv[x]}
            else:
                a, b = n["parents"]
                ii = {form[p]["node_id"]: p for p in tp if p in form and form[p]["node_id"] in (a, b)}
                if set(ii) != {a, b}:
                    val = set(tp)
                else:
                    sa, sb = SIGN[n["op"]]
                    xa, xb = yv[ii[a]], yv[ii[b]]
                    val = ({ii[a]} if (xa if sa > 0 else not xa) == yv[x] else set()) | ({ii[b]} if (xb if sb > 0 else not xb) == yv[x] else set())
            I = inp[(reader, eid, D, x)]
            h = B.cache.get(hashlib.sha256((B.settings + PROMPT_VERSION + I["system"] + I["user"]).encode()).hexdigest())
            cands = set(re.findall(r"^\[([^\]]+)\]", I["user"].split("Candidate memory items:")[-1], re.M))
            lu = {str(s.get("id", "")).strip("[] ") for s in json.loads(re.search(r"\{.*\}", h["raw"], re.S).group(0)).get("supports", [])} & cands
            for name, E in [("luna", lu), ("deepseek", set(r["obs_parents"]))]:
                c[(name, "agree")] += len(E & val)
                c[(name, "nonagree")] += len(E & (tp - val))
                c[(name, "false")] += len(E - tp)
                c[(name, "jn")] += len(E & val)
                c[(name, "jd")] += len(E | val)
            c["val"] += len(val)
            c["nonagree_total"] += len(tp - val)
            c["n_form"] += 1
    for name in ["deepseek", "luna"]:
        rows.append({"reader_runs": reader, "attributor": name, "recall_value_agreeing_edges": c[(name, "agree")] / c["val"],
                     "recall_non_agreeing_true_edges": c[(name, "nonagree")] / c["nonagree_total"],
                     "false_edges_per_node": c[(name, "false")] / c["n_form"], "jaccard_with_value_agreement": c[(name, "jn")] / c[(name, "jd")],
                     "n_value_edges": int(c["val"]), "n_non_agreeing_true_edges": int(c["nonagree_total"])})
T = pd.DataFrame(rows)
(ROOT / "analysis" / "review").mkdir(parents=True, exist_ok=True)
T.to_csv(ROOT / "analysis" / "review" / "attr_edge_decomposition.csv", index=False)
print(T.round(3).to_string())
