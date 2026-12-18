"""Checks requested for the appendix (NO API calls; graph replay on the logged formation sets of the LLM-attribution runs,
depth sweep D1-5 and main K=2 setting, both readers; unresolved-attribution formations dropped as elsewhere).

(1) Structural-coverage denominator under three conventions, for each provenance:
    own     pairs (u, x) with x STORED at u's audit under that provenance's own replayed trajectory (Fig. 1 / Fig. 2 convention)
    oracle  pairs with x stored under the ORACLE trajectory (a fixed, provenance-independent denominator)
    all     pairs with x formed before u's audit, stored or not (an earlier counting convention)
(2) Re-check on stored states of two label statistics:
    label disagreement between formation-time and audit-time single-root sensitivity, and
    eventually-stale formations with no formation-time-sensitive bad ancestor, plus audit-time (telescoping).
(3) Value-agreement support control ('value'): for formation x with stored output y, keep a G* parent iff its input value at
    formation points in the direction of y (L1: literal true for YES, false for NO; L2: input equal to y for positively-signed
    inputs, opposite for the negated input of and_not / not_and). Compared with oracle, LLM and rule-based but-for graphs,
    including per-edge agreement with the LLM graph.
Outputs: analysis/review/denominators_{episodes,summary}.csv, analysis/review/sens_label_check.csv, analysis/review/denominators.md"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from generator import claimed_value, eval_l1, eval_l2, generate_base  # noqa: E402

DELAY, NB = 20, 4000
PROVS = ["oracle", "llm", "rule", "value"]
SIGN = {"and": (1, 1), "or": (1, 1), "and_not": (1, -1), "not_and": (-1, 1)}
ep_rows, lab_rows = [], []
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
            dep = "high" if (run == "pv3" and "dep=high" in cond) else "low"
            nodes = {n["node_id"]: n for n in ep["l1"] + ep["l2"]}
            roots = {x["root_id"]: x for x in ep["roots"]}
            bad = set(ep["error_sets"][dep])
            arr = ep["schedules"]["spread"]
            audit = {u: arr[u] + DELAY for u in bad}
            form = {r["derived_mem_id"]: r for r in recs if r.get("derived_mem_id") and r.get("attr_status") != "unresolved"}
            yv = {x: r["parsed_answer"] == "YES" for x, r in form.items()}

            def held(rid, t, fix=()):
                return roots[rid]["true_value"] if (arr[rid] + DELAY <= t or rid in fix) else claimed_value(roots[rid], rid in bad)

            def rv(nid, t, fix=(), all_true=False):
                n = nodes[nid]
                if n["level"] == 1:
                    return eval_l1(n["form"], [((roots[l["root_id"]]["true_value"] if all_true else held(l["root_id"], t, fix)) == l["trigger_value"])
                                               for l in n["literals"]])
                a, b = n["parents"]
                return eval_l2(n["op"], rv(a, t, fix, all_true), rv(b, t, fix, all_true))

            # ---- provenance graphs
            E = {"oracle": {x: list(r["true_parents"]) for x, r in form.items()}, "llm": {x: list(r["obs_parents"]) for x, r in form.items()},
                 "rule": {}, "value": {}}
            for x, r in form.items():
                n, t = nodes[r["node_id"]], r["time_step"]
                if n["level"] == 1:
                    lit = {l["root_id"]: held(l["root_id"], t) == l["trigger_value"] for l in n["literals"]}
                    vals = [lit[l["root_id"]] for l in n["literals"]]
                    base = eval_l1(n["form"], vals)
                    E["rule"][x] = [p for p in r["true_parents"] if p not in lit or eval_l1(
                        n["form"], [(not v) if l["root_id"] == p else v for l, v in zip(n["literals"], vals)]) != base]
                    E["value"][x] = [p for p in r["true_parents"] if p not in lit or lit[p] == yv[x]]
                else:
                    a, b = n["parents"]
                    inp = {form[p]["node_id"]: p for p in r["true_parents"] if p in form and form[p]["node_id"] in (a, b)}
                    if set(inp) != {a, b}:
                        E["rule"][x] = E["value"][x] = list(r["true_parents"])
                        continue
                    xa, xb = yv[inp[a]], yv[inp[b]]
                    base = eval_l2(n["op"], xa, xb)
                    E["rule"][x] = ([inp[a]] if eval_l2(n["op"], not xa, xb) != base else []) + \
                                   ([inp[b]] if eval_l2(n["op"], xa, not xb) != base else [])
                    sa, sb = SIGN[n["op"]]
                    E["value"][x] = ([inp[a]] if (xa if sa > 0 else not xa) == yv[x] else []) + \
                                    ([inp[b]] if (xb if sb > 0 else not xb) == yv[x] else [])

            def clo(ed, x, seen=None):
                seen = set() if seen is None else seen
                for p in ed[x]:
                    if p not in seen:
                        seen.add(p)
                        if p in form:
                            clo(ed, p, seen)
                return seen
            anc = {x: clo(E["oracle"], x) for x in form}
            reach = {p: {x: clo(E[p], x) for x in form} for p in PROVS}

            def stored_sets(prov):
                inv, out = set(), {}
                for u in sorted(bad, key=audit.get):
                    st = [x for x, r in form.items() if r["time_step"] < audit[u] and x not in inv]
                    out[u] = set(st)
                    inv |= {x for x in st if u in reach[prov][x]}
                return out, inv
            S = {p: stored_sets(p) for p in PROVS}
            key = dict(run=run, reader=reader, depth=D if run == "depth" else "v0.3", dependence=dep, episode_id=eid)
            for prov in PROVS:
                c = defaultdict(float)
                for u in bad:
                    a = audit[u]
                    for x, r in form.items():
                        if r["time_step"] >= a or u not in anc[x]:
                            continue
                        hit = u in reach[prov][x]
                        post = rv(r["node_id"], a + 0.5)
                        sens = rv(r["node_id"], a - 0.5) != post
                        stale = yv[x] != post
                        for conv, member in [("own", x in S[prov][0][u]), ("oracle", x in S["oracle"][0][u]), ("all", True)]:
                            if member:
                                c[f"{conv}_struct_n"] += 1
                                c[f"{conv}_struct_hit"] += hit
                                c[f"{conv}_sens_n"] += sens
                                c[f"{conv}_sens_hit"] += sens and hit
                                c[f"{conv}_stale_n"] += stale
                                c[f"{conv}_stale_hit"] += stale and hit
                inv = S[prov][1]
                for x, r in form.items():
                    if any(u in anc[x] and r["time_step"] < audit[u] for u in bad) and yv[x] != rv(r["node_id"], 0, all_true=True):
                        c["need_n"] += 1
                        c["residual"] += x not in inv
                c["rederive"] = len(inv)
                c["edges"] = sum(len(v) for v in E[prov].values())
                c["tp"] = sum(len(set(E[prov][x]) & set(form[x]["true_parents"])) for x in form)
                c["n_true"] = sum(len(r["true_parents"]) for r in form.values())
                c["n_form"] = len(form)
                c["agree_llm"] = sum(len(set(E[prov][x]) & set(E["llm"][x])) for x in form)
                c["union_llm"] = sum(len(set(E[prov][x]) | set(E["llm"][x])) for x in form)
                ep_rows.append({**key, "prov": prov, **c})
            # ---- (2) label check: formation-time vs audit-time sensitivity, on all / oracle-stored / llm-stored pairs
            for u in bad:
                a = audit[u]
                for x, r in form.items():
                    if r["time_step"] >= a or u not in anc[x]:
                        continue
                    t = r["time_step"]
                    lab_rows.append({**key, "u": u, "x": x, "sens_form": rv(r["node_id"], t) != rv(r["node_id"], t, fix=(u,)),
                                     "sens_audit": rv(r["node_id"], a - 0.5) != rv(r["node_id"], a + 0.5),
                                     "stored_oracle": x in S["oracle"][0][u], "stored_llm": x in S["llm"][0][u],
                                     "eventually_stale_rule": rv(r["node_id"], t) != rv(r["node_id"], 0, all_true=True),
                                     "replaced_before_any_flip_llm": None})
        print(run, reader, flush=True)
EP = pd.DataFrame(ep_rows).fillna(0)
(ROOT / "analysis" / "review").mkdir(parents=True, exist_ok=True)
EP.to_csv(ROOT / "analysis" / "review" / "denominators_episodes.csv", index=False)
L = pd.DataFrame(lab_rows)
rng = np.random.default_rng(9)


def rc(g, num, den, idx):
    nu, de = g[num].values, g[den].values
    bs = nu[idx].sum(1) / np.maximum(de[idx].sum(1), 1e-9)
    return nu.sum() / max(de.sum(), 1e-9), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


out = []
for (run, reader), g in EP.groupby(["run", "reader"], sort=False):
    for D in (sorted(g.depth.unique(), key=str) + ["all"]):
        h = g if D == "all" else g[g.depth == D]
        W = {p: h[h.prov == p].groupby("episode_id").sum(numeric_only=True) for p in PROVS}
        eps = sorted(W["oracle"].index)
        idx = rng.integers(0, len(eps), (NB, len(eps)))
        for p in PROVS:
            w = W[p].loc[eps]
            row = {"run": run, "reader": reader, "depth": D, "prov": p, "n_episodes": len(eps)}
            for conv in ["own", "oracle", "all"]:
                for obj in ["struct", "sens", "stale"]:
                    e, lo, hi = rc(w, f"{conv}_{obj}_hit", f"{conv}_{obj}_n", idx)
                    row.update({f"{conv}_{obj}_cov": e, f"{conv}_{obj}_lo": lo, f"{conv}_{obj}_hi": hi, f"{conv}_{obj}_n": int(w[f"{conv}_{obj}_n"].sum())})
            for m, num, den in [("residual", "residual", "need_n"), ("precision", "tp", "edges"), ("recall", "tp", "n_true"),
                                ("jaccard_with_llm", "agree_llm", "union_llm")]:
                e, lo, hi = rc(w, num, den, idx)
                row.update({m: e, f"{m}_lo": lo, f"{m}_hi": hi})
            row["edges_per_node"] = w.edges.sum() / w.n_form.sum()
            row["rederive_per_cell"] = w.rederive.sum() / len(h[h.prov == p])
            out.append(row)
S = pd.DataFrame(out)
S.to_csv(ROOT / "analysis" / "review" / "denominators_summary.csv", index=False)

lab = []
for (run, reader), g in L.groupby(["run", "reader"], sort=False):
    for name, m in [("all formed before audit (earlier convention)", np.ones(len(g), bool)), ("stored, oracle trajectory", g.stored_oracle.values),
                    ("stored, LLM trajectory", g.stored_llm.values)]:
        h = g[m]
        dis = (h.sens_form != h.sens_audit)
        lab.append({"run": run, "reader": reader, "pair_set": name, "pairs": len(h), "disagree": int(dis.sum()),
                    "disagree_share": dis.mean(), "form_only": int((h.sens_form & ~h.sens_audit).sum()),
                    "audit_only": int((~h.sens_form & h.sens_audit).sum())})
    # node-level: eventually-stale formations with no formation-time / audit-time sensitive bad ancestor
    for name, col in [("all formations (earlier convention)", None), ("formation stored at >=1 audit of a bad ancestor, oracle", "stored_oracle"),
                      ("formation stored at >=1 audit of a bad ancestor, LLM", "stored_llm")]:
        h = g if col is None else g[g[col]]
        nd = h.groupby(["depth", "dependence", "episode_id", "x"]).agg(es=("eventually_stale_rule", "first"), f=("sens_form", "any"), a=("sens_audit", "any"))
        lab.append({"run": run, "reader": reader, "pair_set": "NODE: " + name, "pairs": int(nd.es.sum()),
                    "disagree": int((nd.es & ~nd.f).sum()), "disagree_share": (nd.es & ~nd.f).sum() / max(nd.es.sum(), 1),
                    "form_only": None, "audit_only": int((nd.es & ~nd.a).sum())})
LB = pd.DataFrame(lab)
LB.to_csv(ROOT / "analysis" / "review" / "sens_label_check.csv", index=False)
cols = ["run", "reader", "depth", "prov", "own_struct_cov", "own_struct_n", "oracle_struct_cov", "oracle_struct_n", "all_struct_cov",
        "all_struct_n", "own_sens_cov", "own_stale_cov", "oracle_stale_cov", "residual", "precision", "recall", "jaccard_with_llm",
        "edges_per_node", "rederive_per_cell"]
md = ["# Denominator check, label re-check, value-agreement control (no API calls)\n",
      "## (1)+(3) Coverage under three denominators; provenance comparison incl. value-agreement\n",
      S[cols].round(3).to_markdown(index=False),
      "\n## (2) Formation-time vs audit-time sensitivity (pair rows: disagree = pairs where the labels differ; "
      "NODE rows: pairs = eventually-stale formations, disagree = none of their bad ancestors is formation-time sensitive, "
      "audit_only = none is audit-time sensitive)\n", LB.round(3).to_markdown(index=False)]
(ROOT / "analysis" / "review" / "denominators.md").write_text("\n".join(md), encoding="utf-8")
print(S[S.depth == "all"][cols].round(3).to_string())
print(LB.round(3).to_string())
