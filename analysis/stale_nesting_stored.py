"""Three-set disagreement counted over STORED states (corrects analysis/review/stale_nesting.csv, which counted every
formation formed before the audit, including ones an earlier repair had already replaced).
For each audit of bad root u and each formation x stored at a_u^- (not invalidated by an earlier audit's repair under
the given provenance) with u in x's G* lineage:
  sens   audit-time single-root sensitivity;  stale  stored output != rule value just after the audit
  stale-not-sens split:  reader_error  -> stored output != rule value at x's own formation time (wrong when written)
                         earlier_audit -> stored output was right when written; an earlier audit of another root changed it
Also counts stale stored states outside u's lineage (same split). Trajectories: oracle (every structural descendant of
an audited root is replaced) and llm (logged attributor edges; the real system). No API calls.
Output: analysis/review/stale_nesting_stored.csv"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from generator import claimed_value, eval_l1, eval_l2, generate_base  # noqa: E402

DELAY = 20
rows = []
for run in ["depth", "pv3"]:
    for reader in ["luna_api", "deepseek"]:
        f = ROOT / "runs" / "raw" / (f"v04_depth_{reader}" if run == "depth" else f"v02_PV3_{reader}") / "calls.jsonl"
        G = defaultdict(list)
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            if "true_parents" in r and "prov=llm" in r["condition"]:
                G[(r["episode_id"], r.get("depth"), r["condition"])].append(r)
        for (eid, D, cond), recs in G.items():
            ep = json.loads((ROOT / "data" / "depth_episodes" / f"{eid}_D{D}_low.json").read_text()) if run == "depth" else generate_base(int(eid[2:]))
            dep = "low" if run == "depth" or "dep=high" not in cond else "high"
            nodes = {n["node_id"]: n for n in ep["l1"] + ep["l2"]}
            roots = {x["root_id"]: x for x in ep["roots"]}
            bad = set(ep["error_sets"][dep])
            arr = ep["schedules"]["spread"]
            audit = {u: arr[u] + DELAY for u in bad}
            form = {r["derived_mem_id"]: r for r in recs if r.get("derived_mem_id") and r.get("attr_status") != "unresolved"}

            def rv(nid, t):
                n = nodes[nid]
                if n["level"] == 1:
                    return eval_l1(n["form"], [(roots[l["root_id"]]["true_value"] if arr[l["root_id"]] + DELAY <= t
                                                else claimed_value(roots[l["root_id"]], l["root_id"] in bad)) == l["trigger_value"]
                                               for l in n["literals"]])
                a, b = n["parents"]
                return eval_l2(n["op"], rv(a, t), rv(b, t))

            def closure(edges, x, seen=None):
                seen = set() if seen is None else seen
                for p in edges[x]:
                    if p not in seen:
                        seen.add(p)
                        if p in form:
                            closure(edges, p, seen)
                return seen
            E = {"oracle": {x: r["true_parents"] for x, r in form.items()}, "llm": {x: r["obs_parents"] for x, r in form.items()}}
            anc = {x: closure(E["oracle"], x) for x in form}
            for prov, ed in E.items():
                reach = {x: closure(ed, x) for x in form}
                invalid = set()
                c = defaultdict(int)
                for u in sorted(bad, key=audit.get):
                    a = audit[u]
                    stored = [x for x, r in form.items() if r["time_step"] < a and x not in invalid]
                    for x in stored:
                        r = form[x]
                        y = r["parsed_answer"] == "YES"
                        post = rv(r["node_id"], a + 0.5)
                        sens = rv(r["node_id"], a - 0.5) != post
                        stale = y != post
                        why = "reader_error" if y != rv(r["node_id"], r["time_step"]) else "earlier_audit"
                        if u in anc[x]:
                            c["struct"] += 1
                            c["sens"] += sens
                            c["stale"] += stale
                            c["sens_and_stale"] += sens and stale
                            c["sens_not_stale"] += sens and not stale
                            if stale and not sens:
                                c[f"stale_not_sens_{why}"] += 1
                        elif stale:
                            c[f"out_of_lineage_stale_{why}"] += 1
                    invalid |= {x for x in stored if u in reach[x]}
                rows.append({"run": run, "reader": reader, "depth": D if run == "depth" else "v0.3", "episode_id": eid,
                             "dependence": dep, "trajectory": prov, **c})
        print(run, reader, flush=True)
T = pd.DataFrame(rows).fillna(0)
(ROOT / "analysis" / "review").mkdir(parents=True, exist_ok=True)
T.to_csv(ROOT / "analysis" / "review" / "stale_nesting_stored_episodes.csv", index=False)
S = T.groupby(["run", "reader", "trajectory"], sort=False).sum(numeric_only=True).reset_index()
S.to_csv(ROOT / "analysis" / "review" / "stale_nesting_stored.csv", index=False)
print(S.to_string())
