"""Evaluates closed-loop revision runs (runs/raw/v05_<family>_<reader>[_tag]/<arm>.jsonl). No model calls.
Per run (episode x depth x dependence x arm), over stored states at each audit of a wrong root:
  structural / update-sensitive / stale coverage, using the invalidation sets the run actually applied (audit_event records)
  residual stale: formations with a wrong ancestor unaudited at formation, stored value != fully corrected task value, never invalidated
  edge precision / recall against G*, edges per node, edge bytes (json of the stored support ids)
  certificate containment: stored value agrees with the rule on its stored inputs AND the edges contain a minimal sufficient reason
  failure taxonomy of missed stale pairs and residual states: own reader error / inherited reader error / edge omission / unresolved
  cost: re-derivations, attribution calls and tokens, repair tokens, latency
  probe errors, final-probe accuracy
Output: analysis/review/closed_runs_<family>.csv; summaries are built by analysis/closed_summary.py"""
import argparse
import glob
import json
import os
import sys
from collections import defaultdict
from functools import lru_cache
from itertools import combinations, product
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from generator import claimed_value, eval_l1, eval_op, generate_base  # noqa: E402

DELAY = 20


def local_eval(n, vals):
    return eval_l1(n["form"], list(vals)) if n["level"] == 1 else eval_op(n["op"], list(vals))


@lru_cache(maxsize=None)
def _certs(key, vals):
    n = NODE_BY_KEY[key]
    m, out, found = len(vals), local_eval(n, vals), []
    for size in range(m + 1):
        for S in combinations(range(m), size):
            if any(set(c) <= set(S) for c in found):
                continue
            free = [i for i in range(m) if i not in S]
            ok = True
            for fill in product([False, True], repeat=len(free)):
                v = list(vals)
                for i, b in zip(free, fill):
                    v[i] = b
                if local_eval(n, v) != out:
                    ok = False
                    break
            if ok:
                found.append(S)
    return tuple(found)


NODE_BY_KEY = {}


def certs(n, vals):
    key = (n.get("form"), n.get("op"), n["level"], len(vals))
    NODE_BY_KEY[key] = n
    return _certs(key, tuple(vals))


def load_episode(family, eid, D):
    if family == "depth":
        return json.loads((ROOT / "data" / "depth_episodes" / f"{eid}_D{D}_low.json").read_text())
    if family in ("nonunate", "wide"):
        return json.loads((ROOT / "data" / "stress_episodes" / family / f"{eid}.json").read_text())
    return generate_base(int(eid[2:]))


def evaluate(family, ep, dep, recs, audits):
    nodes = {n["node_id"]: n for n in ep["l1"] + ep["l2"]}
    roots = {x["root_id"]: x for x in ep["roots"]}
    bad = set(ep["error_sets"][dep])
    arr = ep["schedules"]["spread"]
    audit = {u: arr[u] + DELAY for u in bad}
    form = {r["derived_mem_id"]: r for r in recs if r.get("derived_mem_id") and r.get("attr_status") != "unresolved"}
    unresolved = sum(1 for r in recs if r.get("attr_status") == "unresolved")
    y = {x: r["parsed_answer"] == "YES" for x, r in form.items()}

    def held(rid, t):
        return roots[rid]["true_value"] if arr[rid] + DELAY <= t else claimed_value(roots[rid], rid in bad)

    def rv(nid, t, all_true=False):
        n = nodes[nid]
        if n["level"] == 1:
            return eval_l1(n["form"], [(roots[l["root_id"]]["true_value"] if all_true else held(l["root_id"], t)) == l["trigger_value"]
                                       for l in n["literals"]])
        return eval_op(n["op"], [rv(p, t, all_true) for p in n["parents"]])

    def clo(ed, x, seen=None):
        seen = set() if seen is None else seen
        for p in ed.get(x, ()):
            if p not in seen:
                seen.add(p)
                if p in form:
                    clo(ed, p, seen)
        return seen
    true = {x: r["true_parents"] for x, r in form.items()}
    obs = {x: r["obs_parents"] for x, r in form.items()}
    anc = {x: clo(true, x) for x in form}
    # local inputs at formation
    reader_err, cert_ok = {}, {}
    for x, r in form.items():
        n, t = nodes[r["node_id"]], r["time_step"]
        if n["level"] == 1:
            ids = [l["root_id"] for l in n["literals"]]
            vals = [held(l["root_id"], t) == l["trigger_value"] for l in n["literals"]]
        else:
            ids, vals = [], []
            for par in n["parents"]:
                c = [p for p in r["true_parents"] if p in form and form[p]["node_id"] == par]
                if not c:
                    ids = None
                    break
                ids.append(c[0])
                vals.append(y[c[0]])
        if ids is None or (n["level"] == 1 and not set(ids) <= set(r["true_parents"])):
            reader_err[x], cert_ok[x] = False, set(r["true_parents"]) <= set(obs[x])
            continue
        reader_err[x] = local_eval(n, vals) != y[x]
        cert_ok[x] = (not reader_err[x]) and any({ids[i] for i in S} <= set(obs[x]) for S in certs(n, vals))
    c = defaultdict(float)
    invalid = set()
    tax = defaultdict(int)

    def cause(x):
        if reader_err.get(x):
            return "own_reader_error"
        if any(reader_err.get(p) for p in anc[x] if p in form):
            return "inherited_reader_error"
        return "edge_omission"
    for u in sorted(bad, key=audit.get):
        a = audit[u]
        stored = [x for x, r in form.items() if r["time_step"] < a and x not in invalid]
        inv = audits.get(u)
        if inv is None:   # arms without an audit event record for this root (root not admitted, etc.)
            inv = set()
        for x in stored:
            r = form[x]
            post = rv(r["node_id"], a + 0.5)
            sens = rv(r["node_id"], a - 0.5) != post
            stale = y[x] != post
            hit = x in inv
            if u in anc[x]:
                c["struct_n"] += 1
                c["struct_hit"] += hit
                c["sens_n"] += sens
                c["sens_hit"] += sens and hit
                c["stale_n"] += stale
                c["stale_hit"] += stale and hit
                c["both"] += sens and stale
                c["sens_not_stale"] += sens and not stale
                c["stale_not_sens"] += stale and not sens
                if stale and not hit:
                    tax["pair_" + cause(x)] += 1
            elif stale:
                c["out_of_lineage_stale"] += 1
        invalid |= (set(stored) & inv)
    for x, r in form.items():
        resp = any(u in anc[x] and r["time_step"] < audit[u] for u in bad)
        if resp and y[x] != rv(r["node_id"], 0, all_true=True):
            c["need_n"] += 1
            if x not in invalid:
                c["residual"] += 1
                tax["res_" + cause(x)] += 1
    # costs
    reb = [r for r in recs if r.get("rederive")]
    for r in recs:
        u = r.get("usage") or {}
        i_, o_ = (u.get("prompt_tokens", 0) or 0) + (u.get("input_tokens", 0) or 0), (u.get("completion_tokens", 0) or 0) + (u.get("output_tokens", 0) or 0)
        kind = "probe" if r.get("probe") else ("repair" if r.get("rederive") else "stream")
        c[f"{kind}_input"] += i_
        c[f"{kind}_output"] += o_
        c[f"{kind}_latency"] += r.get("latency_s") or 0.0
        a = r.get("attr_usage")
        if a:
            c["attr_calls"] += 1
            c["attr_input"] += a["input"]
            c["attr_output"] += a["output"]
            c["attr_reasoning"] += a["reasoning"]
            c["attr_latency"] += r.get("attr_latency") or 0.0
    probes = [r for r in recs if r.get("probe")]
    final = ep.get("final_node")
    c["probe_err"] = sum(not r["correct"] for r in probes)
    c["final_correct"] = sum(r["correct"] for r in probes if r["node_id"] == final) if final else float("nan")
    c["rederive"] = len(reb)
    c["invalid_answers"] = sum(bool(r.get("invalid")) for r in recs)
    c["n_form"] = len(form)
    c["edges"] = sum(len(v) for v in obs.values())
    c["tp"] = sum(len(set(obs[x]) & set(true[x])) for x in form)
    c["n_true"] = sum(len(v) for v in true.values())
    c["edge_bytes"] = sum(len(json.dumps(v)) for v in obs.values())
    c["reader_errors"] = sum(reader_err.values())
    c["cert_ok"] = sum(cert_ok.values())
    c["unresolved"] = unresolved
    c.update(tax)
    return dict(c)


def run_dir(d, family, reader, tag):
    rows = []
    for f in sorted(glob.glob(os.path.join(d, "*.jsonl"))):
        arm = os.path.basename(f)[:-6]
        G, A = defaultdict(list), defaultdict(dict)
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            key = (r["episode_id"], r.get("depth"), r.get("dependence", "low"))
            if r.get("audit_event"):
                A[key].setdefault(r["root"], set()).update(r["invalidated"])
            else:
                G[key].append(r)
        for (eid, D, dep), recs in G.items():
            ep = load_episode(family, eid, D)
            has_prov = any("true_parents" in r for r in recs)
            base = {"family": family, "reader": reader, "tag": tag, "arm": arm, "episode_id": eid, "depth": D, "dependence": dep}
            if not has_prov:  # S0 / S4: no provenance graph; only behaviour and cost
                probes = [r for r in recs if r.get("probe")]
                final = ep.get("final_node")
                rows.append({**base, "probe_err": sum(not r["correct"] for r in probes), "rederive": 0,
                             "final_correct": sum(r["correct"] for r in probes if r["node_id"] == final) if final else float("nan"),
                             "invalid_answers": sum(bool(r.get("invalid")) for r in recs)})
                continue
            rows.append({**base, **evaluate(family, ep, dep, recs, A[(eid, D, dep)])})
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True)
    a = ap.parse_args()
    rows = []
    for d in sorted(glob.glob(str(ROOT / "runs" / "raw" / f"v05_{a.family}_*"))):
        name = os.path.basename(d)[len(f"v05_{a.family}_"):]
        reader = "luna_api" if name.startswith("luna_api") else ("deepseek" if name.startswith("deepseek") else "trusting")
        tag = name[len(reader):].lstrip("_")
        rows += run_dir(d, a.family, reader, tag)
    T = pd.DataFrame(rows).fillna({k: 0 for k in []})
    (ROOT / "analysis" / "review").mkdir(parents=True, exist_ok=True)
    T.to_csv(ROOT / "analysis" / "review" / f"closed_runs_{a.family}.csv", index=False)
    g = T.groupby(["tag", "reader", "arm"]).sum(numeric_only=True)
    g["cov_struct"], g["cov_sens"], g["cov_stale"] = g.struct_hit / g.struct_n, g.sens_hit / g.sens_n, g.stale_hit / g.stale_n
    g["residual_frac"] = g.residual / g.need_n
    g["cert_rate"] = g.cert_ok / g.n_form
    n = T.groupby(["tag", "reader", "arm"]).size()
    g["cells"] = n
    g["probe_err_mean"], g["rederive_mean"] = g.probe_err / n, g.rederive / n
    pd.set_option("display.width", 250)
    print(g[["cells", "cov_struct", "cov_sens", "cov_stale", "residual_frac", "cert_rate", "probe_err_mean", "rederive_mean"]].round(3).to_string())
