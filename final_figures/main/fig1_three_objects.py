"""MAIN Fig. 1 -- Three repair-relevant objects.
A: schematic DAG (one corrected root u; structural / audit-time update-sensitive / actually-stale are marked per node;
   deliberately not a Venn diagram -- the three sets are not nested).
B: coverage of each object by LLM material-support provenance vs derivation depth, per reader.
C: lifecycle outcome: residual stale fraction after repair (LLM vs oracle) and absolute post-repair probe errors
   (no repair / LLM / oracle).
Sources: analysis/review/stale_episode_counts.csv (depth sweep replay of the logged LLM-attribution runs),
runs/parsed/v04_depth_{reader}_s0-49.csv (logged probe errors)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import (C_OBJ, C_PROV, OBJ_LABEL, PAR, READERS, boot_idx, ci_err, mean, plt, ratio, save,  # noqa: E402
                    stale_counts)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

E = stale_counts()
E = E[E.run == "depth"]
rows = []
for reader, rname in READERS:
    P = pd.concat([pd.read_csv(PAR / f"v04_depth_{reader}_s0-49.csv")])
    P["arm"] = np.where(P.strategy == "S0", "no_repair", P.prov)
    for D in ["1", "2", "3", "4", "5"]:
        g = E[(E.reader == reader) & (E.depth == D)]
        eps = sorted(g.episode_id.unique())
        idx = boot_idx(len(eps), f"fig1|{reader}|{D}")
        L = g[g.prov == "llm"].set_index("episode_id").loc[eps]
        O = g[g.prov == "oracle"].set_index("episode_id").loc[eps]
        base = {"reader": rname, "depth": int(D), "n_episodes": len(eps)}
        for obj, num, den in [("struct", "struct_hit", "struct_n"), ("sens", "sens_hit", "sens_n"), ("stale", "stale_in_hit", "stale_in_n")]:
            e, lo, hi = ratio(L[num], L[den], idx)
            rows.append({**base, "panel": "B", "metric": f"coverage_{obj}", "series": "llm", "value": e, "lo": lo, "hi": hi,
                         "n_units": int(L[den].sum())})
        for prov, T in [("llm", L), ("oracle", O)]:
            e, lo, hi = ratio(T.residual, T.need_n, idx)
            rows.append({**base, "panel": "C", "metric": "residual_stale_fraction", "series": prov, "value": e, "lo": lo, "hi": hi,
                         "n_units": int(T.need_n.sum())})
        pe = P[P.depth == int(D)].pivot_table(index="episode_id", columns="arm", values="probe_err", aggfunc="mean").loc[eps]
        for arm, lab in [("no_repair", "no_repair"), ("llm:deepseek", "llm"), ("oracle", "oracle")]:
            e, lo, hi = mean(pe[arm], idx)
            rows.append({**base, "panel": "C", "metric": "post_repair_probe_errors_per_episode", "series": lab, "value": e, "lo": lo,
                         "hi": hi, "n_units": len(eps)})
        e, lo, hi = mean(pe["llm:deepseek"] - pe["oracle"], idx)
        rows.append({**base, "panel": "C", "metric": "probe_error_diff_llm_minus_oracle", "series": "llm-oracle", "value": e,
                     "lo": lo, "hi": hi, "n_units": len(eps)})
T = pd.DataFrame(rows)

fig = plt.figure(figsize=(7.2, 5.6))
gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 1.0], hspace=0.38, wspace=0.42)
# ---------------- A: schematic
ax = fig.add_subplot(gs[0, :])
ax.set_xlim(-0.08, 10), ax.set_ylim(-0.35, 3.5), ax.axis("off")
ax.set_title("A   One correction of root u: three different objects (stored states; sens and stale differ only via reader errors)", loc="left", fontweight="bold")
RX, DX, BX, NX, W = 0.0, 3.0, 5.25, 6.25, 2.05
roots = {"u": (2.55, "u: claimed F → audited T"), "r2": (1.75, "r2 = T"), "r3": (0.95, "r3 = T"), "r4": (0.15, "r4 = F")}
derived = [("x1", 2.75, "u ∨ r2", "T → T", "T", (1, 0, 0), "structural only (value cannot change)"),
           ("x2", 2.15, "u ∧ r3", "F → T", "F", (1, 1, 1), "structural, sensitive and stale"),
           ("x3", 1.55, "u ∨ r4", "F → T", "T", (1, 1, 0), "sensitive, not stale: reader error already matches new value"),
           ("x4", 0.95, "u ∨ r2", "T → T", "F", (1, 0, 1), "stale, not sensitive: reader error when written"),
           ("y", 0.2, "r3 ∧ r4", "F → F", "T", (0, 0, 1), "stale outside u's lineage: reader error u cannot fix")]
parents = {"x1": ["u", "r2"], "x2": ["u", "r3"], "x3": ["u", "r4"], "x4": ["u", "r2"], "y": ["r3", "r4"]}
for k, (y, lab) in roots.items():
    ax.add_patch(FancyBboxPatch((RX, y), W, 0.4, boxstyle="round,pad=0.02", fc="#FBE3E3" if k == "u" else "#F2F2F2",
                                ec="#C44E52" if k == "u" else "#999999", lw=0.8))
    ax.text(RX + W / 2, y + 0.2, lab, ha="center", va="center", fontsize=6.5)
for d, y, rule, pp, st, mem, note in derived:
    for p in parents[d]:
        ax.annotate("", xy=(DX - 0.03, y + 0.2), xytext=(RX + W + 0.03, roots[p][0] + 0.2),
                    arrowprops=dict(arrowstyle="-|>", lw=0.6, color="#C44E52" if p == "u" else "#BBBBBB", shrinkA=0, shrinkB=0))
    ax.add_patch(FancyBboxPatch((DX, y - 0.02), 2.0, 0.44, boxstyle="round,pad=0.02", fc="white", ec="#555555", lw=0.8))
    ax.text(DX + 1.0, y + 0.29, f"{d} = {rule}", ha="center", va="center", fontsize=6.5, fontweight="bold")
    ax.text(DX + 1.0, y + 0.09, f"rule {pp};  stored {st}", ha="center", va="center", fontsize=5.8)
    for i, (obj, m) in enumerate(zip(["struct", "sens", "stale"], mem)):
        ax.add_patch(plt.Rectangle((BX + i * 0.28, y + 0.06), 0.22, 0.3, fc=C_OBJ[obj] if m else "white", ec=C_OBJ[obj], lw=0.9))
    ax.text(NX, y + 0.2, note, ha="left", va="center", fontsize=6.0, color="#333333")
for i, obj in enumerate(["struct", "sens", "stale"]):
    ax.add_patch(plt.Rectangle((BX + i * 0.28, 3.3), 0.22, 0.14, fc=C_OBJ[obj], ec=C_OBJ[obj]))
ax.text(NX, 3.37, "badges: structural descendant | audit-time update-sensitive | actually stale stored state", fontsize=6.0, va="center")
ax.text(0.1, -0.28, "stored = reader output in memory just before u's audit;  rule pre → post = rule value under the memory state "
        "just before → just after the audit", fontsize=5.8, color="#555555", va="center")

# ---------------- B: coverage vs depth
hB = []
for j, (reader, rname) in enumerate(READERS):
    ax = fig.add_subplot(gs[1, j])
    for obj, mk in [("struct", "o"), ("sens", "^"), ("stale", "s")]:
        s = T[(T.reader == rname) & (T.metric == f"coverage_{obj}")]
        h = ax.errorbar(s.depth + {"struct": -0.12, "sens": 0, "stale": 0.12}[obj], s.value, yerr=ci_err(s.value, s.lo, s.hi),
                        color=C_OBJ[obj], marker=mk, ms=3.5, lw=1.1, capsize=1.5, label=OBJ_LABEL[obj])
        if j == 0:
            hB.append(h)
    ax.set_ylim(0.35, 1.04), ax.set_xticks(range(1, 6)), ax.set_xlabel("derivation depth D")
    ax.set_title(("B   " if j == 0 else "") + f"{rname}", loc="left", fontweight="bold" if j == 0 else "normal")
    if j == 0:
        ax.set_ylabel("coverage by LLM-provenance repair")
# ---------------- C: lifecycle outcome
hC = []
for j, (reader, rname) in enumerate(READERS):
    ax = fig.add_subplot(gs[1, 2 + j])
    for ser, lab, c, mk, off in [("no_repair", "probe errors / episode: no repair", "#7F7F7F", "x", -0.15),
                                 ("llm", "probe errors / episode: LLM provenance", C_PROV["llm"], "o", 0),
                                 ("oracle", "probe errors / episode: oracle provenance", C_PROV["oracle"], "D", 0.15)]:
        s = T[(T.reader == rname) & (T.metric == "post_repair_probe_errors_per_episode") & (T.series == ser)]
        h = ax.errorbar(s.depth + off, s.value, yerr=ci_err(s.value, s.lo, s.hi), color=c, marker=mk, ms=3.2, lw=1.0, capsize=1.5, label=lab)
        if j == 0:
            hC.append(h)
    s = T[(T.reader == rname) & (T.metric == "residual_stale_fraction") & (T.series == "llm")]
    h = ax.errorbar(s.depth + 0.3, s.value, yerr=ci_err(s.value, s.lo, s.hi), color=C_OBJ["stale"], marker="s", ms=3.2, lw=1.0, ls="--",
                    capsize=1.5, label="residual stale fraction: LLM (oracle = 0)")
    if j == 0:
        hC.append(h)
    ax.set_ylim(-0.03, 1.05), ax.set_xticks(range(1, 6)), ax.set_xlabel("derivation depth D")
    ax.set_title(("C   " if j == 0 else "") + f"{rname}", loc="left", fontweight="bold" if j == 0 else "normal")
    if j == 0:
        ax.set_ylabel("errors / episode   or   fraction")
fig.legend(handles=hB, loc="lower left", bbox_to_anchor=(0.06, -0.075), ncol=1, frameon=False, fontsize=6.3)
fig.legend(handles=hC, loc="lower left", bbox_to_anchor=(0.52, -0.1), ncol=1, frameon=False, fontsize=6.3)
meta = {"sources": ["analysis/review/stale_episode_counts.csv (analysis/stale_decomposition.py; replay of logged LLM-attribution depth runs)",
                    "runs/parsed/v04_depth_luna_api_s0-49.csv", "runs/parsed/v04_depth_deepseek_s0-49.csv"],
        "excluded": "14 formations with unresolved attribution (after the single 32k rescue) are dropped from the replayed graphs; "
                    "no other cells excluded",
        "n": "50 episodes per reader per depth (LOW dependence); attributor = deepseek-flash for both readers",
        "ci": "episode-cluster paired bootstrap (4000 draws), one index set per reader x depth shared by all series"}
save(fig, "main", "fig1_three_objects", T, meta)
print(T[T.metric.isin(["coverage_struct", "coverage_sens", "coverage_stale"])].groupby(["reader", "metric"]).value.agg(["min", "max"]).round(3))
