"""Three-layer decomposition: structural lineage -> update-induced semantic change -> actually stale STORED state.
NO API calls; frozen episodes + rescued call logs (LLM-attribution runs; unresolved formations dropped).

Per audit of bad root u at time a_u, over derived formations x STORED at a_u^- (formed before a_u and not already
invalidated by an earlier audit's repair under the provenance in question):
  A_struct(u)  u in x's true (G*) ancestry
  A_sens(u)    audit-time single-root sensitivity: rule value of x with memory state at a_u^- vs a_u^+ differs
  A_stale(u)   stored reader output y_x != y*_x(a_u^+), the rule value under the memory state right after the audit
               (secondary: y_x != ground truth). A_stale is defined over ALL stored formations, so stale states outside
               A_struct(u) (pre-existing reader errors) are counted separately.
Provenances, all evaluated as reachability on the SAME logged formation set (no re-generation):
  oracle (G*), llm (logged attributor edges), rand (Monte Carlo: per formation, the attributor's count of true edges
  drawn uniformly from G*, attributor's non-G* edges kept; NS samples, actual reachability per sampled graph),
  rule (but-for criticality: keep a G* parent iff flipping its formation-time input alone flips the output; in
  over-determined cases, e.g. OR with both inputs true, no parent is kept).
Residual stale: formation x with >=1 bad ancestor unaudited at formation and y_x != ground truth that no audit's
repair ever reaches (it stays stored to the t=46 probe).
Outputs: analysis/review/stale_*.csv, analysis/review/stale_decomposition.md"""
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from generator import claimed_value, eval_l1, eval_l2, generate_base  # noqa: E402

OUT = ROOT / "analysis" / "review"
OUT.mkdir(parents=True, exist_ok=True)
NS = 200
NB = 2000
DELAY = 20
PROVS = ["oracle", "llm", "rand", "rule"]


def load(run, reader):
    f = ROOT / "runs" / "raw" / (f"v04_depth_{reader}" if run == "depth" else f"v02_PV3_{reader}") / "calls.jsonl"
    g = defaultdict(list)
    for line in open(f, encoding="utf-8"):
        r = json.loads(line)
        if "true_parents" in r and "prov=llm" in r["condition"]:
            g[(r["episode_id"], r.get("depth"), r["condition"])].append(r)
    return g


def reach_set(form, edges, u):
    """formations whose edge-closure reaches root u"""
    memo = {}

    def reach(y, stack=()):
        if y in memo:
            return memo[y]
        hit = any(p == u or (p in form and p not in stack and reach(p, stack + (y,))) for p in edges[y])
        memo[y] = hit
        return hit
    return {x for x in form if reach(x)}


def replay(form, edges, bad, audit, anc_of, labels):
    """Replays the audit sequence on the logged formation set under one provenance.
    Returns per-episode counters: pair-level coverage numerators/denominators and residual stale."""
    c = defaultdict(float)
    invalid = set()
    for u in sorted(bad, key=audit.get):
        a = audit[u]
        R = reach_set(form, edges, u)
        stored = [x for x, r in form.items() if r["time_step"] < a and x not in invalid]
        for x in stored:
            s, se, st, stt = labels[(u, x)]
            hit = x in R
            if u in anc_of[x]:
                c["struct_n"] += 1
                c["struct_hit"] += hit
                if se:
                    c["sens_n"] += 1
                    c["sens_hit"] += hit
            if st:
                key = "stale_in" if u in anc_of[x] else "stale_out"
                c[key + "_n"] += 1
                c[key + "_hit"] += hit
            if stt and u in anc_of[x]:
                c["staletruth_n"] += 1
                c["staletruth_hit"] += hit
        c["rederive"] += sum(1 for x in stored if x in R)
        invalid |= {x for x in stored if x in R}
    for x, r in form.items():
        if labels[("need", x)]:
            c["need_n"] += 1
            c["residual"] += x not in invalid
    return c


ep_rows, edge_rows, pair_rows = [], [], []
for run in ["depth", "pv3"]:
    for reader in ["luna_api", "deepseek"]:
        for (eid, D, cond), recs in sorted(load(run, reader).items()):
            if run == "depth":
                ep = json.loads((ROOT / "data" / "depth_episodes" / f"{eid}_D{D}_low.json").read_text())
                dep = "low"
            else:
                ep = generate_base(int(eid[2:]))
                dep = "high" if "dep=high" in cond else "low"
            nodes = {n["node_id"]: n for n in ep["l1"] + ep["l2"]}
            roots = {x["root_id"]: x for x in ep["roots"]}
            bad = set(ep["error_sets"][dep])
            arr = ep["schedules"]["spread"]
            audit = {u: arr[u] + DELAY for u in bad}
            form = {r["derived_mem_id"]: r for r in recs if r.get("derived_mem_id") and r.get("attr_status") != "unresolved"}

            def rv(nid, t, all_true=False):
                n = nodes[nid]
                if n["level"] == 1:
                    vals = [(roots[l["root_id"]]["true_value"] if (all_true or arr[l["root_id"]] + DELAY <= t)
                             else claimed_value(roots[l["root_id"]], l["root_id"] in bad)) == l["trigger_value"] for l in n["literals"]]
                    return eval_l1(n["form"], vals)
                a, b = n["parents"]
                return eval_l2(n["op"], rv(a, t, all_true), rv(b, t, all_true))

            def anc(x, seen=None):
                seen = set() if seen is None else seen
                for p in form[x]["true_parents"]:
                    if p not in seen:
                        seen.add(p)
                        if p in form:
                            anc(p, seen)
                return seen
            anc_of = {x: anc(x) for x in form}
            yv = {x: r["parsed_answer"] == "YES" for x, r in form.items()}
            labels = {}
            for u in bad:
                a = audit[u]
                for x, r in form.items():
                    if r["time_step"] >= a:
                        continue
                    pre, post = rv(r["node_id"], a - 0.5), rv(r["node_id"], a + 0.5)
                    labels[(u, x)] = (u in anc_of[x], pre != post, yv[x] != post, yv[x] != rv(r["node_id"], 0, True))
            for x, r in form.items():
                resp = any(u in anc_of[x] and r["time_step"] < audit[u] for u in bad)
                labels[("need", x)] = resp and yv[x] != rv(r["node_id"], 0, True)

            # provenance edge sets
            edges = {"oracle": {x: list(r["true_parents"]) for x, r in form.items()},
                     "llm": {x: list(r["obs_parents"]) for x, r in form.items()}}
            rule, overdet = {}, 0
            for x, r in form.items():
                n, t = nodes[r["node_id"]], r["time_step"]
                keep = []
                if n["level"] == 1:
                    lits = n["literals"]
                    vals = [(roots[l["root_id"]]["true_value"] if arr[l["root_id"]] + DELAY <= t
                             else claimed_value(roots[l["root_id"]], l["root_id"] in bad)) == l["trigger_value"] for l in lits]
                    base = eval_l1(n["form"], vals)
                    for p in r["true_parents"]:
                        idx = [i for i, l in enumerate(lits) if l["root_id"] == p]
                        v2 = [(not v) if i in idx else v for i, v in enumerate(vals)]
                        if not idx or eval_l1(n["form"], v2) != base:
                            keep.append(p)
                else:
                    a, b = n["parents"]
                    inp = {form[p]["node_id"]: p for p in r["true_parents"] if p in form and form[p]["node_id"] in (a, b)}
                    if set(inp) != {a, b}:
                        keep = list(r["true_parents"])
                    else:
                        xa, xb = yv[inp[a]], yv[inp[b]]
                        base = eval_l2(n["op"], xa, xb)
                        keep = ([inp[a]] if eval_l2(n["op"], not xa, xb) != base else []) + \
                               ([inp[b]] if eval_l2(n["op"], xa, not xb) != base else [])
                        keep += [p for p in r["true_parents"] if p not in inp.values()]
                overdet += (len(keep) == 0)
                rule[x] = keep
            edges["rule"] = rule
            key = dict(run=run, reader=reader, depth=D if run == "depth" else "v0.3", dependence=dep, episode_id=eid)
            for prov in ["oracle", "llm", "rule"]:
                c = replay(form, edges[prov], bad, audit, anc_of, labels)
                ep_rows.append({**key, "prov": prov, **c})
                tp = sum(len(set(e) & set(form[x]["true_parents"])) for x, e in edges[prov].items())
                edge_rows.append({**key, "prov": prov, "n_form": len(form), "edges": sum(len(e) for e in edges[prov].values()),
                                  "tp": tp, "n_true": sum(len(r["true_parents"]) for r in form.values()),
                                  "overdetermined": overdet if prov == "rule" else 0})
            rng = random.Random(f"{run}|{reader}|{eid}|{D}|{cond}")
            acc = defaultdict(float)
            e_tot = tp_tot = 0
            for _ in range(NS):
                e = {}
                for x, r in form.items():
                    tp_ = list(r["true_parents"])
                    k = len(set(tp_) & set(r["obs_parents"]))
                    e[x] = rng.sample(tp_, k) + [p for p in r["obs_parents"] if p not in tp_]
                for kk, v in replay(form, e, bad, audit, anc_of, labels).items():
                    acc[kk] += v / NS
                e_tot += sum(len(v) for v in e.values()) / NS
                tp_tot += sum(len(set(v) & set(form[x]["true_parents"])) for x, v in e.items()) / NS
            ep_rows.append({**key, "prov": "rand", **acc})
            edge_rows.append({**key, "prov": "rand", "n_form": len(form), "edges": e_tot, "tp": tp_tot,
                              "n_true": sum(len(r["true_parents"]) for r in form.values()), "overdetermined": 0})
            # label cross-tab at pair level (stored under the logged LLM trajectory is replay-dependent; use all
            # formations formed before the audit, i.e. provenance-free)
            for (u, x), (s, se, st, stt) in ((k, v) for k, v in labels.items() if k[0] != "need"):
                if s:
                    pair_rows.append({**key, "u": u, "x": x, "sens": se, "stale": st, "stale_truth": stt})
        print(run, reader, "done", flush=True)

E = pd.DataFrame(ep_rows).fillna(0)
E.to_csv(OUT / "stale_episode_counts.csv", index=False)
ED = pd.DataFrame(edge_rows)
ED.to_csv(OUT / "stale_edge_stats.csv", index=False)
PR = pd.DataFrame(pair_rows)
PR.to_csv(OUT / "stale_pair_labels.csv", index=False)
RNG = np.random.default_rng(11)


def ratio_ci(g, num, den):
    est = g[num].sum() / max(g[den].sum(), 1e-9)
    n = len(g)
    idx = RNG.integers(0, n, (NB, n))
    nu, de = g[num].values[idx].sum(1), g[den].values[idx].sum(1)
    bs = nu / np.where(de > 0, de, np.nan)
    return est, np.nanpercentile(bs, 2.5), np.nanpercentile(bs, 97.5)


rows = []
for (run, reader, D, prov), g in E.groupby(["run", "reader", "depth", "prov"], sort=False):
    row = {"run": run, "reader": reader, "depth": D, "prov": prov}
    for name, num, den in [("cov_struct", "struct_hit", "struct_n"), ("cov_sens", "sens_hit", "sens_n"),
                           ("cov_stale", "stale_in_hit", "stale_in_n"), ("cov_stale_truth", "staletruth_hit", "staletruth_n"),
                           ("residual_stale", "residual", "need_n")]:
        row[name], row[name + "_lo"], row[name + "_hi"] = ratio_ci(g, num, den)
    row["n_struct"], row["n_sens"], row["n_stale_in"], row["n_stale_out"] = (g.struct_n.sum(), g.sens_n.sum(), g.stale_in_n.sum(), g.stale_out_n.sum())
    row["rederive_per_ep"] = g.rederive.mean()
    row["need_n"] = g.need_n.sum()
    rows.append(row)
S = pd.DataFrame(rows)
S.to_csv(OUT / "stale_summary.csv", index=False)

eds = ED.groupby(["run", "reader", "prov"], sort=False).agg(n_form=("n_form", "sum"), edges=("edges", "sum"), tp=("tp", "sum"),
                                                             n_true=("n_true", "sum"), overdet=("overdetermined", "sum")).reset_index()
eds["edges_per_node"] = eds.edges / eds.n_form
eds["edge_precision"] = eds.tp / eds.edges
eds["edge_recall"] = eds.tp / eds.n_true
eds["overdetermined_share"] = eds.overdet / eds.n_form
eds.to_csv(OUT / "stale_edge_summary.csv", index=False)

# nesting of the three sets over structural pairs (formation-time of pair; provenance-free)
nest = PR.groupby(["run", "reader", "depth"], sort=False).apply(lambda h: pd.Series({
    "struct": len(h), "sens": int(h.sens.sum()), "stale": int(h.stale.sum()),
    "sens_and_stale": int((h.sens & h.stale).sum()), "stale_not_sens": int((h.stale & ~h.sens).sum()),
    "sens_not_stale": int((h.sens & ~h.stale).sum())})).reset_index()
nest.to_csv(OUT / "stale_nesting.csv", index=False)

f3 = lambda r, k: f"{r[k]:.3f} [{r[k + '_lo']:.3f},{r[k + '_hi']:.3f}]"  # noqa: E731
md = ["# Structural → update-sensitive → actually stale stored state (no API calls)\n",
      "Coverage = share of the set reachable by the repair of u (episode-cluster 95% CI). Residual = share of repair-responsible "
      "formations whose stored value is wrong w.r.t. ground truth that no repair ever reaches.\n",
      "| run | reader | D | prov | struct | sens (audit) | stale (stored, in-lineage) | stale vs truth | residual stale | re-deriv./ep |",
      "|---|---|---|---|---|---|---|---|---|---|"]
for _, r in S.iterrows():
    md.append(f"| {r.run} | {r.reader} | {r.depth} | {r.prov} | {f3(r, 'cov_struct')} | {f3(r, 'cov_sens')} | {f3(r, 'cov_stale')} | "
              f"{f3(r, 'cov_stale_truth')} | {f3(r, 'residual_stale')} | {r.rederive_per_ep:.2f} |")
md += ["\n## Set sizes and nesting (structural pairs, all formations formed before the audit)\n", nest.to_markdown(index=False),
       "\n## Stale stored states outside the lineage of u (pre-existing reader errors; not repairable by u)\n",
       S[S.prov == "llm"][["run", "reader", "depth", "n_stale_in", "n_stale_out"]].to_markdown(index=False),
       "\n## Provenance edge statistics\n",
       eds[["run", "reader", "prov", "edges_per_node", "edge_precision", "edge_recall", "overdetermined_share"]].round(3).to_markdown(index=False)]
(OUT / "stale_decomposition.md").write_text("\n".join(md), encoding="utf-8")
print("\n".join(md))
