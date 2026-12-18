"""Public-benchmark summary for the revision (no model calls).
1. LLM attribution vs oracle path support on MemoryAgentBench multi-hop: accuracy, structural / sensitive / stale coverage, edge
   P/R, repair work, attribution cost. CIs: unit bootstrap and fact-component bootstrap (units sharing any subject-relation key on
   their pre- or post-correction path are one cluster), paired across methods.
2. Unit-selection accounting per split and order (questions, skipped by reason, kept), and why original and reversed differ.
3. Fig. 3 write-back x validity interaction under component clustering.
Output: analysis/review/public_llm_summary.csv, public_llm_paired.csv, public_unit_accounting.csv, public_interaction_clustered.csv"""
import json
import sys
import zlib
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from layerb_mh import build_units  # noqa: E402

PAR, REV = ROOT / "runs" / "parsed", ROOT / "analysis" / "review"
REV.mkdir(parents=True, exist_ok=True)
NB = 4000
SPLITS, ORDERS, READERS = ["mh_6k", "mh_32k"], ["reversed", "original"], [("luna_api", "Luna"), ("deepseek", "DeepSeek")]


def idx_for(n, key):
    return np.random.default_rng([20261107, zlib.crc32(key.encode())]).integers(0, n, (NB, n))


def components(units):
    G = nx.Graph()
    for u in units:
        G.add_node(("u", u["unit_id"]))
        for k, _ in list(u["old_path"]) + list(u["final_path"]):
            G.add_edge(("u", u["unit_id"]), ("k", tuple(k)))
    comp = {}
    for i, c in enumerate(nx.connected_components(G)):
        for x in c:
            if x[0] == "u":
                comp[x[1]] = i
    return comp


def ratio(num, den, idx):
    bs = num[idx].sum(1) / np.where(den[idx].sum(1) > 0, den[idx].sum(1), np.nan)
    e = num.sum() / den.sum() if den.sum() else np.nan
    return e, np.nanpercentile(bs, 2.5), np.nanpercentile(bs, 97.5)


acc_rows, sum_rows, pair_rows, acct_rows, inter_rows = [], [], [], [], []
for split in SPLITS:
    for order in ORDERS:
        W, units, skipped = build_units(order == "reversed", split)
        comp = components(units)
        ids = sorted(comp)
        cmap = np.array([comp[i] for i in ids])
        ncomp = len(set(comp.values()))
        acct_rows.append({"split": split, "order": order, "kept_units": len(units), **skipped,
                          "fact_components": ncomp, "largest_component": pd.Series(cmap).value_counts().max(),
                          "mean_hops": float(np.mean([len(u["rels"]) for u in units])), "max_hops": max(len(u["rels"]) for u in units)})
        design = {u["unit_id"]: any(o != f for (_, o), (_, f) in zip(u["old_path"][:-1], u["final_path"][:-1])) for u in units}
        for reader, rname in READERS:
            tag = f"v05_public_{split.replace('_', '')}_{reader}_{order}"
            d = pd.read_csv(PAR / f"{tag}.csv")
            ev = pd.read_csv(PAR / f"{tag}_events.csv")
            W_acc = d.pivot(index="unit_id", columns="method", values="probe_correct").astype(float).loc[ids]
            uidx = idx_for(len(ids), tag + "|unit")
            comps = sorted(set(cmap))
            byc = {c: np.where(cmap == c)[0] for c in comps}
            cidx = idx_for(len(comps), tag + "|comp")

            def comp_boot(fn):
                out = []
                for row in cidx:
                    ii = np.concatenate([byc[comps[j]] for j in row])
                    out.append(fn(ii))
                return np.nanpercentile(out, 2.5), np.nanpercentile(out, 97.5)
            for m in W_acc.columns:
                v = W_acc[m].values
                ulo, uhi = np.percentile(v[uidx].mean(1), [2.5, 97.5])
                clo, chi = comp_boot(lambda ii: v[ii].mean())
                row = {"split": split, "order": order, "reader": rname, "method": m, "n_units": len(ids), "n_components": ncomp, "accuracy": v.mean(),
                       "acc_lo_unit": ulo, "acc_hi_unit": uhi, "acc_lo_comp": clo, "acc_hi_comp": chi}
                g = d[d.method == m].set_index("unit_id").reindex(ids)
                if m not in ("OFF", "S0"):
                    e = ev[ev.method == m]
                    for name, flag in [("struct", "struct"), ("sens", "sens"), ("stale", "in_lineage_stale")]:
                        s = e[e[flag]].groupby("unit_id").reached.agg(["sum", "count"]).reindex(ids).fillna(0)
                        est, lo, hi = ratio(s["sum"].values, s["count"].values, uidx)
                        row.update({f"cov_{name}": est, f"cov_{name}_lo": lo, f"cov_{name}_hi": hi, f"n_{name}": int(s["count"].sum())})
                    row.update({"edge_precision": g.edge_hit.sum() / max(g.edge_obs.sum(), 1), "edge_recall": g.edge_hit.sum() / max(g.edge_true.sum(), 1),
                                "edges_per_formation": g.edge_obs.sum() / max(g.attr_calls.sum(), 1) if m not in ("oracle", "conservative") else np.nan,
                                "rederive_per_unit": g.rederive_calls_counted.mean(), "attr_calls_per_unit": g.attr_calls.mean(),
                                "attr_input_per_unit": g.attr_input.mean(), "attr_output_per_unit": g.attr_output.mean(),
                                "attr_latency_per_unit": g.attr_latency.mean(), "repair_input_per_unit": g.repair_input.mean(),
                                "repair_output_per_unit": g.repair_output.mean(), "repair_latency_per_unit": g.repair_latency.mean(),
                                "stale_left_per_unit": g.stale_left.mean(), "attr_unresolved": g.attr_unresolved.sum(),
                                "structural_share_sensitive": row.get("n_sens", 0) / max(row.get("n_struct", 1), 1)})
                sum_rows.append(row)
            for a, b in [("llm", "oracle"), ("llm", "S0"), ("oracle", "S0"), ("llm", "OFF"), ("matched:0", "llm"), ("conservative", "oracle")]:
                dv = W_acc[a].values - W_acc[b].values
                ulo, uhi = np.percentile(dv[uidx].mean(1), [2.5, 97.5])
                clo, chi = comp_boot(lambda ii: dv[ii].mean())
                inv = np.array([design[i] for i in ids])
                pair_rows.append({"split": split, "order": order, "reader": rname, "a": a, "b": b, "diff": dv.mean(), "lo_unit": ulo, "hi_unit": uhi,
                                  "lo_comp": clo, "hi_comp": chi, "a_right_b_wrong": int((dv > 0).sum()), "a_wrong_b_right": int((dv < 0).sum()),
                                  "diff_invalid_units": dv[inv].mean(), "n_invalid": int(inv.sum())})
            inv = np.array([design[i] for i in ids])
            dd = W_acc["S0"].values - W_acc["OFF"].values

            def inter(ii):
                a_, b_ = inv[ii], ~inv[ii]
                return dd[ii][a_].mean() - dd[ii][b_].mean() if a_.any() and b_.any() else np.nan
            bs_u = np.array([inter(i) for i in uidx])
            clo, chi = comp_boot(inter)
            inter_rows.append({"split": split, "order": order, "reader": rname, "n_valid": int((~inv).sum()), "n_invalid": int(inv.sum()), "n_components": ncomp,
                               "interaction": inter(np.arange(len(ids))), "lo_unit": np.nanpercentile(bs_u, 2.5), "hi_unit": np.nanpercentile(bs_u, 97.5),
                               "lo_comp": clo, "hi_comp": chi})
S = pd.DataFrame(sum_rows)
S.to_csv(REV / "public_llm_summary.csv", index=False)
P = pd.DataFrame(pair_rows)
P.to_csv(REV / "public_llm_paired.csv", index=False)
A = pd.DataFrame(acct_rows)
A.to_csv(REV / "public_unit_accounting.csv", index=False)
I = pd.DataFrame(inter_rows)
I.to_csv(REV / "public_interaction_clustered.csv", index=False)
pd.set_option("display.width", 260)
print(A.round(2).to_string())
print(I.round(3).to_string())
print(P[P.a == "llm"].round(3).to_string())
print(S[S.method == "llm"][["split", "order", "reader", "accuracy", "cov_struct", "cov_sens", "cov_stale", "cov_stale_lo", "cov_stale_hi", "n_struct", "n_sens", "n_stale",
                            "edge_precision", "edge_recall", "rederive_per_unit", "attr_input_per_unit", "attr_output_per_unit", "attr_latency_per_unit"]].round(3).to_string())
