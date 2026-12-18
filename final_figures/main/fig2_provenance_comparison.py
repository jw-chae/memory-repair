"""MAIN Fig. 2 -- Same graph budget, different repair value.
Provenances replayed on the SAME logged formation set of the LLM-attribution depth runs (D = 1..5 pooled per episode):
Oracle structural (G*), LLM material-support (logged attributor edges), Rule-based but-for (keep a G* parent iff
flipping its formation-time input alone flips the output; none kept when over-determined), Matched random (200
sampled graphs per episode cell: the attributor's count of G* edges drawn uniformly from G*, attributor's non-G* edges
kept; actual reachability per sampled graph).
A: edges/node, edge precision, edge recall.  B: coverage of actually stale stored states.
C: residual stale fraction vs re-derivations per episode (repair work).
Sources: analysis/review/stale_episode_counts.csv, analysis/review/stale_edge_stats.csv (analysis/stale_decomposition.py)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import C_PROV, PROV_LABEL, READERS, REV, boot_idx, ci_err, plt, ratio, save, stale_counts  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PROVS = ["oracle", "llm", "value", "rule", "rand"]
E = stale_counts()
ED = pd.read_csv(REV / "stale_edge_stats.csv")
ED["depth"] = ED.depth.astype(str).str.replace(".0", "", regex=False)
# value-agreement support: same replay convention (own-trajectory stored states), from analysis/review_denominators.py
V = pd.read_csv(REV / "denominators_episodes.csv")
V = V[V.prov == "value"].rename(columns={"own_struct_hit": "struct_hit", "own_struct_n": "struct_n", "own_sens_hit": "sens_hit",
                                         "own_sens_n": "sens_n", "own_stale_hit": "stale_in_hit", "own_stale_n": "stale_in_n"})
V["depth"] = V.depth.astype(str).str.replace(".0", "", regex=False)
E = pd.concat([E, V[["run", "reader", "depth", "dependence", "episode_id", "prov", "struct_hit", "struct_n", "sens_hit", "sens_n",
                     "stale_in_hit", "stale_in_n", "residual", "need_n", "rederive"]]], ignore_index=True)
ED = pd.concat([ED, V[["run", "reader", "depth", "dependence", "episode_id", "prov", "n_form", "edges", "tp", "n_true"]]], ignore_index=True)
rows = []
for run, lab in [("depth", "depth sweep D1-5 (pooled per episode)"), ("pv3", "main setting (K=2, LOW+HIGH)")]:
    for reader, rname in READERS:
        g = E[(E.run == run) & (E.reader == reader)]
        eps = sorted(g.episode_id.unique())
        idx = boot_idx(len(eps), f"fig2|{run}|{reader}")
        for prov in PROVS:
            A = g[g.prov == prov].groupby("episode_id").sum(numeric_only=True).loc[eps]
            ncell = g[g.prov == prov].groupby("episode_id").size().loc[eps]
            B = ED[(ED.run == run) & (ED.reader == reader) & (ED.prov == prov)].groupby("episode_id").sum(numeric_only=True).loc[eps]
            base = {"setting": lab, "reader": rname, "provenance": prov, "n_episodes": len(eps), "n_cells": int(ncell.sum())}
            for m, num, den in [("edges_per_node", B.edges, B.n_form), ("edge_precision", B.tp, B.edges), ("edge_recall", B.tp, B.n_true),
                                ("coverage_structural", A.struct_hit, A.struct_n), ("coverage_sensitive", A.sens_hit, A.sens_n),
                                ("coverage_stale", A.stale_in_hit, A.stale_in_n), ("residual_stale_fraction", A.residual, A.need_n),
                                ("rederivations_per_episode_cell", A.rederive, ncell)]:
                e, lo, hi = ratio(num, den, idx)
                rows.append({**base, "metric": m, "value": e, "lo": lo, "hi": hi})
T = pd.DataFrame(rows)
M = T[T.setting.str.startswith("depth")]

fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), gridspec_kw={"width_ratios": [1.25, 1.0, 1.15], "wspace": 0.42})
# A: edge stats (reader-pooled bars would hide nothing: attributor identical; show Luna-reader runs, DeepSeek in CSV/table)
ax = axes[0]
mets = [("edge_precision", "precision"), ("edge_recall", "recall")]
w = 0.16
for i, prov in enumerate(PROVS):
    for j, (m, _) in enumerate(mets):
        s = M[(M.provenance == prov) & (M.metric == m)]
        x = j + (i - 2) * w
        ax.bar([x - 0.037, x + 0.037], s.value, width=0.07, color=C_PROV[prov], edgecolor="white", lw=0.3,
               label=(f"{PROV_LABEL[prov]}  [edges/node " + " | ".join(f"{v:.2f}" for v in M[(M.provenance == prov) & (M.metric == 'edges_per_node')].value) + "]") if j == 0 else None, hatch=None)
        ax.errorbar([x - 0.037, x + 0.037], s.value, yerr=ci_err(s.value, s.lo, s.hi), fmt="none", ecolor="black", lw=0.6, capsize=1)
ax.set_xticks([0, 1], [l for _, l in mets]), ax.set_ylim(0, 1.08), ax.set_ylabel("edge-level score (bar pairs: Luna | DeepSeek runs)", fontsize=6.5)
ax.set_xlim(-0.5, 1.5)
ax.set_title("A   Graph statistics", loc="left", fontweight="bold")
# B: stale coverage
ax = axes[1]
for i, prov in enumerate(PROVS):
    s = M[(M.provenance == prov) & (M.metric == "coverage_stale")]
    xs = np.arange(2) + (i - 2) * 0.16
    ax.bar(xs, s.value, width=0.15, color=C_PROV[prov], edgecolor="white", lw=0.3)
    ax.errorbar(xs, s.value, yerr=ci_err(s.value, s.lo, s.hi), fmt="none", ecolor="black", lw=0.6, capsize=1.2)
ax.set_xticks([0, 1], [r for _, r in READERS]), ax.set_ylim(0, 1.08), ax.set_ylabel("coverage of actually stale stored states")
ax.set_title("B   What repair reaches", loc="left", fontweight="bold")
# C: residual vs work
ax = axes[2]
for prov in PROVS:
    for (reader, rname), mk in zip(READERS, ["o", "s"]):
        r = M[(M.provenance == prov) & (M.reader == rname)].set_index("metric")
        x, y = r.loc["rederivations_per_episode_cell"], r.loc["residual_stale_fraction"]
        ax.errorbar(x.value, y.value, xerr=[[x.value - x.lo], [x.hi - x.value]], yerr=[[max(y.value - y.lo, 0)], [max(y.hi - y.value, 0)]],
                    color=C_PROV[prov], marker=mk, ms=4.5, lw=0.8, capsize=1.2, mfc=C_PROV[prov] if mk == "o" else "white")
ax.set_xlabel("re-derivations / episode (work)"), ax.set_ylabel("residual stale fraction after repair")
ax.set_ylim(-0.02, 0.3)
ax.set_title("C   Consequence vs work", loc="left", fontweight="bold")
ax.plot([], [], "o", color="#555555", label="Luna"), ax.plot([], [], "s", color="#555555", mfc="white", label="DeepSeek")
ax.legend(loc="upper right", frameon=False, fontsize=6)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.26), fontsize=6.5)
meta = {"sources": ["analysis/review/stale_episode_counts.csv", "analysis/review/stale_edge_stats.csv",
                    "(both from analysis/stale_decomposition.py; rescued LLM-attribution logs runs/raw/v04_depth_*, runs/raw/v02_PV3_*)"],
        "excluded": "14 unresolved-attribution formations dropped from replayed graphs; old independence approximation for random NOT used",
        "n": "figure: depth sweep, 50 episodes x 5 depths per reader (cluster = episode); CSV also has the main K=2 setting "
             "(50 episodes x LOW/HIGH per reader)",
        "ci": "episode-cluster paired bootstrap (4000 draws); one index set per reader shared by all provenances"}
save(fig, "main", "fig2_provenance_comparison", T, meta)
print(M.pivot_table(index=["reader", "provenance"], columns="metric", values="value").round(3).to_string())
