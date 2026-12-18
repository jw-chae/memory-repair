"""Revision main figure: end-to-end runs. Every arm regenerates answers after each repair and refreshes attribution of every (re-)formation.
A, B: post-repair probe errors vs re-derivations per episode for each provenance / policy (depth sweep, D = 1,3,5, on which all arms ran), one panel per reader.
C: stale-state coverage against certificate containment, the share of formations whose stored value agrees with the rule and whose edges contain a minimal sufficient
   reason, across closed-loop arms of the depth sweep and the random / structured edge-loss arms of the main setting.
Sources: analysis/review/closed_summary.csv, analysis/review/fp_fn_sensitivity.csv"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import REV, READERS, plt  # noqa: E402
from common_rev import ARM_COLOR, ARM_LABEL, ARM_MARK, save_rev  # noqa: E402
import pandas as pd  # noqa: E402

C = pd.read_csv(REV / "closed_summary.csv")
C["tag"] = C.tag.fillna("")
D = C[(C.family == "depth") & (C.tag == "") & (C.scope == "D135")]
F = pd.read_csv(REV / "fp_fn_sensitivity.csv")
ARMS = ["S0", "rule", "matched-0", "cert", "value", "llm", "cutoff", "oracle"]
fig = plt.figure(figsize=(7.2, 2.75))
gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.92], wspace=0.32)
handles = {}
OFFSET = {"Luna": {}, "DeepSeek": {}}
for j, (reader, rname) in enumerate(READERS):
    ax = fig.add_subplot(gs[0, j])
    g = D[D.reader == reader].set_index("arm")
    for arm in ARMS:
        if arm not in g.index:
            continue
        r = g.loc[arm]
        h = ax.errorbar(r.rederive, r.probe_err, xerr=[[max(r.rederive - r.rederive_lo, 0)], [max(r.rederive_hi - r.rederive, 0)]],
                        yerr=[[max(r.probe_err - r.probe_err_lo, 0)], [max(r.probe_err_hi - r.probe_err, 0)]], fmt=ARM_MARK[arm], color=ARM_COLOR[arm], ms=5 if arm != "cutoff" else 7,
                        capsize=1.2, lw=0.8, mec="white", mew=0.4, label=ARM_LABEL[arm], zorder=3)
        handles.setdefault(ARM_LABEL[arm], h)
    ax.set_xlabel("re-derivations / episode")
    if j == 0:
        ax.set_ylabel("post-repair probe errors / episode")
    ax.set_title(("A   " if j == 0 else "B   ") + rname, loc="left", fontweight="bold")
    ax.grid(color="#EEEEEE", lw=0.6)
    ax.set_axisbelow(True)
    ax.set_ylim(-0.04, max(0.95, D.probe_err_hi.max() * 1.05))
ax = fig.add_subplot(gs[0, 2])
ax.plot([0, 1], [0, 1], color="#BBBBBB", lw=0.8, ls="--", zorder=1)
F_ = F[~F.prov.isin(["oracle"]) & (F.cov_stale > 0)]
ax.scatter(F_.cert_rate, F_.cov_stale, s=11, facecolor="white", edgecolor="#555555", lw=0.6, label="edge-loss arms, main setting", zorder=2)
A_ = C[(C.family == "depth") & (C.tag == "") & (C.scope == "all") & C.arm.isin(["rule", "cert", "value", "llm", "oracle", "matched-0"])]
A2 = C[(C.family == "depth") & (C.tag == "") & (C.scope == "D135") & (C.arm == "matched-0")]
for _, r in pd.concat([A_[A_.arm != "matched-0"], A2]).iterrows():
    ax.scatter(r.cert_rate, r.cov_stale, marker=ARM_MARK[r.arm], s=20, color=ARM_COLOR[r.arm], edgecolor="white", lw=0.3, zorder=3)
ax.set_xlim(0, 1.04)
ax.set_ylim(0, 1.04)
ax.set_xlabel("certificate containment")
ax.set_ylabel("stale-state coverage")
ax.set_title("C   What predicts coverage", loc="left", fontweight="bold")
ax.legend(frameon=False, fontsize=5.8, loc="lower right", markerscale=1.6)
fig.legend(list(handles.values()), list(handles.keys()), loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.46, -0.2), fontsize=6.3)
save_rev(fig, "fig_closed_loop", D)
print(D[["reader", "arm", "n_cells", "rederive", "probe_err", "cov_stale", "cert_rate", "residual_frac"]].round(3).to_string())
