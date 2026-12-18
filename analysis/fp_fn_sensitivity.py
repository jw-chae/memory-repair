"""False-positive / false-negative edge sensitivity from existing closed-loop runs (no model calls).
runs/raw/v02_PV2_{reader}: oracle, drop:p (each true edge missing with prob p, random), dropspur:pm:ps (plus ps x |true edges| spurious edges),
all closed-loop (answers and repairs were regenerated). Also v02_PV4 (depth: / implicit: structured losses). Coverage metrics use the same evaluator
as the revision runs, with the invalidation sets recomputed from the logged observed graph (closure operator).
Output: analysis/review/fp_fn_sensitivity.csv"""
import json
import re
import sys
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.argv = [sys.argv[0]]
from closed_eval import evaluate  # noqa: E402
sys.path.insert(0, str(ROOT / "src"))
from generator import generate_base  # noqa: E402

rows = []
for run in ["v02_PV2", "v02_PV4"]:
    for reader in ["luna_api", "deepseek"]:
        G = defaultdict(list)
        for line in open(ROOT / "runs" / "raw" / f"{run}_{reader}" / "calls.jsonl", encoding="utf-8"):
            r = json.loads(line)
            G[(r["episode_id"], r["condition"])].append(r)
        for (eid, cond), recs in G.items():
            m = re.search(r"prov=([^|]+)", cond)
            if not m or not any("true_parents" in r for r in recs):
                continue
            dep = "high" if "dep=high" in cond else "low"
            ep = generate_base(int(eid[2:]))
            bad = set(ep["error_sets"][dep])
            form = {r["derived_mem_id"]: r for r in recs if r.get("derived_mem_id")}
            audits = {}
            kids = defaultdict(set)
            for x, r in form.items():
                for p in r["obs_parents"]:
                    kids[p].add(x)
            for u in bad:
                seen, st = set(), [u]
                while st:
                    for c in kids.get(st.pop(), ()):
                        if c not in seen:
                            seen.add(c)
                            st.append(c)
                audits[u] = seen
            rows.append({"run": run, "reader": reader, "episode_id": eid, "dependence": dep, "prov": m.group(1), **evaluate("main", ep, dep, recs, audits)})
    print(run, flush=True)
T = pd.DataFrame(rows).fillna(0)
out = []
for (reader, prov), g in T.groupby(["reader", "prov"]):
    W = g.groupby("episode_id").sum(numeric_only=True)
    n = len(W)
    idx = np.random.default_rng([20261107, zlib.crc32(f"{reader}{prov}".encode())]).integers(0, n, (4000, n))
    cells = g.groupby("episode_id").size().values

    def ratio(a, b):
        A_, B_ = W[a].values, W[b].values
        bs = A_[idx].sum(1) / np.maximum(B_[idx].sum(1), 1e-9)
        return A_.sum() / max(B_.sum(), 1e-9), np.percentile(bs, 2.5), np.percentile(bs, 97.5)
    row = {"reader": reader, "prov": prov, "n_episodes": n, "n_cells": len(g), "invalid_answers": g.invalid_answers.sum()}
    for name, a, b in [("edge_precision", "tp", "edges"), ("edge_recall", "tp", "n_true"), ("cov_struct", "struct_hit", "struct_n"), ("cov_stale", "stale_hit", "stale_n"),
                       ("residual", "residual", "need_n"), ("cert_rate", "cert_ok", "n_form")]:
        row[name], row[name + "_lo"], row[name + "_hi"] = ratio(a, b)
    pe = W.probe_err.values / cells
    row["probe_err"], row["probe_err_lo"], row["probe_err_hi"] = pe.mean(), *np.percentile(pe[idx].mean(1), [2.5, 97.5])
    re_ = W.rederive.values / cells
    row["rederive"] = re_.mean()
    out.append(row)
S = pd.DataFrame(out)
(ROOT / "analysis" / "review").mkdir(parents=True, exist_ok=True)
S.to_csv(ROOT / "analysis" / "review" / "fp_fn_sensitivity.csv", index=False)
pd.set_option("display.width", 220)
print(S[["reader", "prov", "n_cells", "edge_precision", "edge_recall", "cov_struct", "cov_stale", "residual", "cert_rate", "probe_err", "rederive", "invalid_answers"]].round(3).to_string())
