"""Summaries of the closed-loop revision runs with episode-cluster paired bootstrap 95% CIs (no model calls).
Inputs: analysis/review/closed_runs_<family>.csv. Outputs: analysis/review/closed_summary.csv (one row per family x tag x reader x
scope x arm), closed_paired.csv (probe-error and coverage differences against oracle and LLM), closed_taxonomy.csv, closed_cost.csv."""
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REV = ROOT / "analysis" / "review"
REV.mkdir(parents=True, exist_ok=True)
NB = 4000
RATIOS = {"cov_struct": ("struct_hit", "struct_n"), "cov_sens": ("sens_hit", "sens_n"), "cov_stale": ("stale_hit", "stale_n"),
          "residual_frac": ("residual", "need_n"), "cert_rate": ("cert_ok", "n_form"), "edge_precision": ("tp", "edges"),
          "edge_recall": ("tp", "n_true"), "edges_per_node": ("edges", "n_form"), "reader_error_rate": ("reader_errors", "n_form")}
MEANS = ["probe_err", "rederive", "attr_calls", "attr_input", "attr_output", "attr_reasoning", "attr_latency", "repair_input", "repair_output",
         "repair_latency", "stream_input", "stream_output", "edge_bytes", "n_form", "edges", "invalid_answers"]


def idxs(n, key):
    return np.random.default_rng([20261107, zlib.crc32(key.encode())]).integers(0, n, (NB, n))


def ratio(num, den, idx):
    d = den[idx].sum(1)
    bs = num[idx].sum(1) / np.where(d > 0, d, np.nan)
    return (num.sum() / den.sum() if den.sum() else np.nan), np.nanpercentile(bs, 2.5) if np.isfinite(bs).any() else np.nan, np.nanpercentile(bs, 97.5) if np.isfinite(bs).any() else np.nan


rows, paired, tax, cost = [], [], [], []
for fam in sys.argv[1:] or ["depth", "nonunate", "wide", "sens"]:
    p = REV / f"closed_runs_{fam}.csv"
    if not p.exists():
        continue
    T = pd.read_csv(p, low_memory=False)
    T["tag"] = T.tag.fillna("")
    T = T[T.reader != "trusting"]
    for c in set(sum(RATIOS.values(), ())) | set(MEANS):
        if c not in T:
            T[c] = 0.0
    T["cell"] = 1
    scopes = [("all", T)]
    if fam == "depth":
        scopes += [(f"D{int(d)}", T[T.depth == d]) for d in sorted(T.depth.dropna().unique())]
        # paired comparison on the depths where matched random ran
        scopes += [("D135", T[T.depth.isin([1, 3, 5])])]
    for scope, S in scopes:
        for (tag, reader), G in S.groupby(["tag", "reader"]):
            eps = sorted(G.episode_id.unique())
            idx = idxs(len(eps), f"{fam}|{tag}|{reader}|{scope}")
            wide = {}
            for arm, A in G.groupby("arm"):
                W = A.groupby("episode_id").sum(numeric_only=True).reindex(eps)
                ok = W.cell.notna() & (W.cell > 0)
                wide[arm] = W
                row = {"family": fam, "tag": tag, "reader": reader, "scope": scope, "arm": arm, "n_episodes": int(ok.sum()), "n_cells": int(W.cell.sum())}
                if ok.all():
                    use = idx
                    W_ = W
                else:   # arm ran on a subset of episodes (matched random): resample within that subset, same seed
                    sub = np.where(ok)[0]
                    use = idxs(len(sub), f"{fam}|{tag}|{reader}|{scope}|{arm}")
                    W_ = W.iloc[sub]
                for name, (a, b) in RATIOS.items():
                    e, lo, hi = ratio(W_[a].fillna(0).values, W_[b].fillna(0).values, use)
                    row.update({name: e, name + "_lo": lo, name + "_hi": hi})
                for m in MEANS:
                    e, lo, hi = ratio(W_[m].fillna(0).values, W_.cell.values, use)
                    row.update({m: e, m + "_lo": lo, m + "_hi": hi})
                rows.append(row)
                for k in [c for c in A.columns if c.startswith(("pair_", "res_"))]:
                    tax.append({"family": fam, "tag": tag, "reader": reader, "scope": scope, "arm": arm, "kind": k, "count": int(A[k].fillna(0).sum())})
            for base in ("oracle", "llm"):
                if base not in wide:
                    continue
                for arm, W in wide.items():
                    if arm == base:
                        continue
                    common = W.cell.notna() & (W.cell > 0) & wide[base].cell.notna() & (wide[base].cell > 0)
                    sub = np.where(common)[0]
                    if len(sub) == 0:
                        continue
                    W1, W0 = W.iloc[sub], wide[base].iloc[sub]
                    # same cells only: when an arm ran on fewer cells per episode, use the per-cell rate
                    use = idxs(len(sub), f"{fam}|{tag}|{reader}|{scope}|{arm}|{base}")
                    d = (W1.probe_err / W1.cell - W0.probe_err / W0.cell).values
                    paired.append({"family": fam, "tag": tag, "reader": reader, "scope": scope, "arm": arm, "base": base, "metric": "probe_err", "diff": d.mean(),
                                   "lo": np.percentile(d[use].mean(1), 2.5), "hi": np.percentile(d[use].mean(1), 97.5), "n_episodes": len(sub)})
                    d2 = (W1.rederive / W1.cell - W0.rederive / W0.cell).values
                    paired.append({"family": fam, "tag": tag, "reader": reader, "scope": scope, "arm": arm, "base": base, "metric": "rederive", "diff": d2.mean(),
                                   "lo": np.percentile(d2[use].mean(1), 2.5), "hi": np.percentile(d2[use].mean(1), 97.5), "n_episodes": len(sub)})
                    if W1.stale_n.sum() and W0.stale_n.sum():
                        a1, b1, a0, b0 = W1.stale_hit.values, W1.stale_n.values, W0.stale_hit.values, W0.stale_n.values
                        bs = a1[use].sum(1) / np.maximum(b1[use].sum(1), 1e-9) - a0[use].sum(1) / np.maximum(b0[use].sum(1), 1e-9)
                        paired.append({"family": fam, "tag": tag, "reader": reader, "scope": scope, "arm": arm, "base": base, "metric": "cov_stale",
                                       "diff": a1.sum() / b1.sum() - a0.sum() / b0.sum(), "lo": np.percentile(bs, 2.5), "hi": np.percentile(bs, 97.5), "n_episodes": len(sub)})
S = pd.DataFrame(rows)
S.to_csv(REV / "closed_summary.csv", index=False)
P = pd.DataFrame(paired)
P.to_csv(REV / "closed_paired.csv", index=False)
pd.DataFrame(tax).to_csv(REV / "closed_taxonomy.csv", index=False)
pd.set_option("display.width", 260)
cols = ["family", "tag", "reader", "scope", "arm", "n_cells", "cov_struct", "cov_sens", "cov_stale", "residual_frac", "cert_rate", "edge_precision", "edge_recall", "edges_per_node", "probe_err", "rederive", "attr_output"]
print(S[S.scope == "all"][cols].round(3).to_string())
