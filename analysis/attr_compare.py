"""Cross-attributor comparison on identical inputs (NO API calls; reads the cache written by analysis/attr_api.py).
For every formation of the logged depth-sweep LLM-attribution runs (both readers, D = 1..5, 50 episodes), two provenance
graphs on the SAME formation set:
  deepseek  logged deepseek-flash attributor edges (thinking on)      luna  second attributor edges (direct API; default gpt-5.6-luna, effort low)
Formations whose attribution is unresolved under EITHER attributor are dropped from both graphs.
Metrics (replay on stored states, as analysis/stale_decomposition.py): edge precision/recall vs G*, coverage of structural
/ audit-time sensitive / actually stale stored states, residual stale fraction, re-derivations; per-edge agreement.
Episode-cluster paired bootstrap for Luna - DeepSeek differences.
Outputs: analysis/review/attr_<key>_{episodes,summary}.csv, analysis/review/attr_<key>.md"""
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "analysis"))
from generator import claimed_value, eval_l1, eval_l2  # noqa: E402
from attributor import make_attributor  # noqa: E402
from layerb import PROMPT_VERSION  # noqa: E402

DELAY, NB = 20, 4000
KEY = sys.argv[1] if len(sys.argv) > 1 else "luna_api"
_, B = make_attributor(KEY)
inputs = {}
for line in open(ROOT / "runs" / "attr_inputs_depth.jsonl", encoding="utf-8"):
    r = json.loads(line)
    inputs[(r["reader"], r["episode_id"], r["depth"], r["derived_mem_id"])] = r


def luna_edges(inp):
    hit = B.cache.get(hashlib.sha256((B.settings + PROMPT_VERSION + inp["system"] + inp["user"]).encode()).hexdigest())
    if hit is None:
        return "missing"
    if hit.get("unresolved") or not hit.get("raw"):
        return "unresolved"
    cands = set(re.findall(r"^\[([^\]]+)\]", inp["user"].split("Candidate memory items:")[-1], re.M))
    return sorted({str(s.get("id", "")).strip("[] ") for s in json.loads(re.search(r"\{.*\}", hit["raw"], re.S).group(0)).get("supports", [])} & cands)


rows, n_missing = [], 0
for reader in ["luna_api", "deepseek"]:
    G = defaultdict(list)
    for line in open(ROOT / "runs" / "raw" / f"v04_depth_{reader}" / "calls.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if "true_parents" in r and "prov=llm" in r["condition"]:
            G[(r["episode_id"], r["depth"])].append(r)
    for (eid, D), recs in G.items():
        ep = json.loads((ROOT / "data" / "depth_episodes" / f"{eid}_D{D}_low.json").read_text())
        nodes = {n["node_id"]: n for n in ep["l1"] + ep["l2"]}
        roots = {x["root_id"]: x for x in ep["roots"]}
        bad = set(ep["error_sets"]["low"])
        arr = ep["schedules"]["spread"]
        audit = {u: arr[u] + DELAY for u in bad}
        form, E = {}, {"deepseek": {}, "luna": {}}
        skip = False
        for r in recs:
            x = r.get("derived_mem_id")
            if not x or r.get("attr_status") == "unresolved":
                continue
            le = luna_edges(inputs[(reader, eid, D, x)])
            if le == "missing":
                skip = True
                break
            if le == "unresolved":
                continue
            form[x] = r
            E["deepseek"][x], E["luna"][x] = r["obs_parents"], le
        if skip:
            n_missing += 1
            continue

        def rv(nid, t):
            n = nodes[nid]
            if n["level"] == 1:
                return eval_l1(n["form"], [(roots[l["root_id"]]["true_value"] if arr[l["root_id"]] + DELAY <= t
                                            else claimed_value(roots[l["root_id"]], l["root_id"] in bad)) == l["trigger_value"]
                                           for l in n["literals"]])
            a, b = n["parents"]
            return eval_l2(n["op"], rv(a, t), rv(b, t))

        def clo(ed, x, seen=None):
            seen = set() if seen is None else seen
            for p in ed.get(x, []):
                if p not in seen:
                    seen.add(p)
                    if p in form:
                        clo(ed, p, seen)
            return seen
        true = {x: r["true_parents"] for x, r in form.items()}
        anc = {x: clo(true, x) for x in form}
        for prov, ed in E.items():
            reach = {x: clo(ed, x) for x in form}
            c = defaultdict(float)
            invalid = set()
            for u in sorted(bad, key=audit.get):
                a = audit[u]
                stored = [x for x, r in form.items() if r["time_step"] < a and x not in invalid]
                for x in stored:
                    r = form[x]
                    post = rv(r["node_id"], a + 0.5)
                    hit = u in reach[x]
                    if u in anc[x]:
                        c["struct_n"] += 1
                        c["struct_hit"] += hit
                        if rv(r["node_id"], a - 0.5) != post:
                            c["sens_n"] += 1
                            c["sens_hit"] += hit
                        if (r["parsed_answer"] == "YES") != post:
                            c["stale_n"] += 1
                            c["stale_hit"] += hit
                rd = {x for x in stored if u in reach[x]}
                c["rederive"] += len(rd)
                invalid |= rd
            for x, r in form.items():
                resp = any(u in anc[x] and r["time_step"] < audit[u] for u in bad)
                if resp and (r["parsed_answer"] == "YES") != rv(r["node_id"], 99):
                    c["need_n"] += 1
                    c["residual"] += x not in invalid
            c["edges"] = sum(len(v) for v in ed.values())
            c["tp"] = sum(len(set(ed[x]) & set(true[x])) for x in form)
            c["n_true"] = sum(len(v) for v in true.values())
            c["n_form"] = len(form)
            if prov == "luna":
                c["agree_edges"] = sum(len(set(E["luna"][x]) & set(E["deepseek"][x])) for x in form)
                c["union_edges"] = sum(len(set(E["luna"][x]) | set(E["deepseek"][x])) for x in form)
            rows.append({"reader": reader, "episode_id": eid, "depth": D, "attributor": prov, **c})
T = pd.DataFrame(rows).fillna(0)
(ROOT / "analysis" / "review").mkdir(parents=True, exist_ok=True)
T.to_csv(ROOT / "analysis" / "review" / f"attr_{KEY}_episodes.csv", index=False)
print("episode cells skipped (Luna attribution not yet cached):", n_missing)
rng = np.random.default_rng(5)
out = []
METS = [("edge_precision", "tp", "edges"), ("edge_recall", "tp", "n_true"), ("coverage_structural", "struct_hit", "struct_n"),
        ("coverage_sensitive", "sens_hit", "sens_n"), ("coverage_stale", "stale_hit", "stale_n"), ("residual_stale", "residual", "need_n"),
        ("rederive_per_cell", "rederive", "n_cells")]
T["n_cells"] = 1
for (reader, D), g in list(T.groupby(["reader", "depth"])) + [((r, "all"), h) for r, h in T.groupby("reader")]:
    P = {a: h.groupby("episode_id").sum(numeric_only=True) for a, h in g.groupby("attributor")}
    eps = sorted(set(P["luna"].index) & set(P["deepseek"].index))
    idx = rng.integers(0, len(eps), (NB, len(eps)))
    for m, num, den in METS:
        vals = {}
        for a in ["deepseek", "luna"]:
            nu, de = P[a].loc[eps, num].values, P[a].loc[eps, den].values
            vals[a] = (nu.sum() / de.sum(), nu[idx].sum(1) / np.maximum(de[idx].sum(1), 1e-9))
        d = vals["luna"][1] - vals["deepseek"][1]
        out.append({"reader": reader, "depth": D, "metric": m, "n_episodes": len(eps), "deepseek": vals["deepseek"][0],
                    "deepseek_lo": np.percentile(vals["deepseek"][1], 2.5), "deepseek_hi": np.percentile(vals["deepseek"][1], 97.5),
                    "luna": vals["luna"][0], "luna_lo": np.percentile(vals["luna"][1], 2.5), "luna_hi": np.percentile(vals["luna"][1], 97.5),
                    "diff": vals["luna"][0] - vals["deepseek"][0], "diff_lo": np.percentile(d, 2.5), "diff_hi": np.percentile(d, 97.5)})
    a = P["luna"].loc[eps]
    out.append({"reader": reader, "depth": D, "metric": "edge_jaccard_luna_vs_deepseek", "n_episodes": len(eps),
                "luna": a.agree_edges.sum() / a.union_edges.sum()})
S = pd.DataFrame(out)
S.to_csv(ROOT / "analysis" / "review" / f"attr_{KEY}_summary.csv", index=False)
txt = f"# {KEY} vs DeepSeek attributor on identical inputs (depth sweep)\n\n" + S.round(3).to_markdown(index=False)
(ROOT / "analysis" / "review" / f"attr_{KEY}.md").write_text(txt, encoding="utf-8")
print(S[S.depth == "all"].round(3).to_string())
