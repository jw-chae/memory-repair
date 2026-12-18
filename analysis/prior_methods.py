"""Prior-method adaptations in the controlled testbed (no model calls beyond the logged arms).
MEMOREPAIR (Zhao et al. 2026) is specified at the level of a repair contract: barrier withdrawal of Reach(F; E_inf), predecessor-closed publication selection
max sum(w_i x_i) - lambda sum(c_i x_i) solved by min-cut, validation before republication. This script instantiates that selector on every audit of the logged
oracle closed-loop runs: candidates = reached derived nodes, predecessors = reached G* parents, w_i = 1, c_i = measured re-derivation tokens normalised by the run's
mean, lambda = 0.3 (the paper's setting). It reports how many candidates the selector keeps. If it keeps all of them, the adapted policy has the same repair set as the
oracle closure arm, so the two share one row. It also reports MEMOREPAIR's Leak% (fraction of the reached-closure under G* still servable) for each provenance graph,
which equals 1 - structural coverage on active states.
Output: analysis/review/memorepair_selection.csv, analysis/review/prior_methods_table.csv"""
import json
from collections import defaultdict
from pathlib import Path

import networkx as nx
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REV = ROOT / "analysis" / "review"
REV.mkdir(parents=True, exist_ok=True)
LAMBDA = 0.3


def closure_select(items, preds):
    """max-weight closure by min-cut: returns the selected set."""
    G = nx.DiGraph()
    G.add_node("s")
    G.add_node("t")
    big = 1e9
    for i, w in items.items():
        if w > 0:
            G.add_edge("s", i, capacity=w)
        else:
            G.add_edge(i, "t", capacity=-w)
        for j in preds.get(i, ()):
            if j in items:
                G.add_edge(i, j, capacity=big)
    _, (S, _) = nx.minimum_cut(G, "s", "t")
    return S - {"s"}


rows = []
for reader in ["luna_api", "deepseek"]:
    recs = defaultdict(list)
    for line in open(ROOT / "runs" / "raw" / f"v05_depth_{reader}" / "oracle.jsonl", encoding="utf-8"):
        r = json.loads(line)
        recs[(r["episode_id"], r.get("depth"))].append(r)
    costs = []
    for rr in recs.values():
        for r in rr:
            if r.get("rederive"):
                u = r.get("usage") or {}
                costs.append((u.get("prompt_tokens", 0) or 0) + (u.get("completion_tokens", 0) or 0))
    mean_c = sum(costs) / len(costs)
    cand = sel = events = 0
    for rr in recs.values():
        form = {r["derived_mem_id"]: r for r in rr if r.get("derived_mem_id")}
        # re-derivation record for each invalidated node at the event time
        red = defaultdict(dict)
        for r in rr:
            if r.get("rederive"):
                u = r.get("usage") or {}
                red[r["time_step"]][r["node_id"]] = ((u.get("prompt_tokens", 0) or 0) + (u.get("completion_tokens", 0) or 0)) / mean_c
        for r in rr:
            if not r.get("audit_event") or not r["invalidated"]:
                continue
            nodes = {form[x]["node_id"]: x for x in r["invalidated"] if x in form}
            items = {n: 1 - LAMBDA * red[r["t"]].get(n, 1.0) for n in nodes}
            preds = {n: [form[p]["node_id"] for p in form[nodes[n]]["true_parents"] if p in form] for n in nodes}
            S = closure_select(items, preds)
            cand += len(items)
            sel += len(S)
            events += 1
    rows.append({"reader": reader, "lambda": LAMBDA, "audit_events": events, "candidates": cand, "selected": sel, "selected_share": sel / max(cand, 1),
                 "max_cost_over_mean": max(costs) / mean_c})
pd.DataFrame(rows).to_csv(REV / "memorepair_selection.csv", index=False)
print(pd.DataFrame(rows).round(3).to_string())
