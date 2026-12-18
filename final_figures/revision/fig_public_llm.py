"""Revision main figure: LLM attribution replaces oracle path support on public multi-hop memory.
A, B: post-update accuracy per public cell (no write-back, stale retained, oracle support, LLM attribution), one panel per reader.
C: structural vs stale-state coverage of LLM provenance: controlled depth sweep (D = 1..5) against public multi-hop cells. Public chains have no redundant
support, so the two coverages coincide there; the controlled rules are overdetermined, so stale coverage sits far above structural coverage.
Sources: analysis/review/public_llm_summary.csv, public_llm_paired.csv, closed_summary.csv"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import REV, plt, READERS  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from common_rev import ARM_COLOR, OUT, save_rev  # noqa: E402

S = pd.read_csv(REV / "public_llm_summary.csv")
C = pd.read_csv(REV / "closed_summary.csv")
cells = [("mh_6k", "reversed", "short, reversed"), ("mh_32k", "reversed", "long, reversed"), ("mh_6k", "original", "short, original"), ("mh_32k", "original", "long, original")]
fig = plt.figure(figsize=(7.2, 2.55))
gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.08], wspace=0.33)
arms = [("OFF", "no write-back", "o", "#7F7F7F"), ("S0", "stale retained", "s", "#C44E52"), ("oracle", "oracle path support", "D", ARM_COLOR["oracle"]), ("llm", "LLM attribution", "^", ARM_COLOR["llm"])]
handles = {}
for j, (reader, rname) in enumerate(READERS):
    ax = fig.add_subplot(gs[0, j])
    for i, (sp, od, lab) in enumerate(cells):
        g = S[(S.split == sp) & (S.order == od) & (S.reader == rname)].set_index("method")
        y = len(cells) - 1 - i
        ax.plot([g.loc["S0", "accuracy"], g.loc["oracle", "accuracy"]], [y, y], color="#CCCCCC", lw=1, zorder=1)
        for k, (m, l, mk, col) in enumerate(arms):
            r = g.loc[m]
            off = {"OFF": 0.18, "S0": 0.0, "oracle": -0.0, "llm": -0.18}[m]
            h = ax.errorbar(r.accuracy, y + off, xerr=[[r.accuracy - r.acc_lo_unit], [r.acc_hi_unit - r.accuracy]], fmt=mk, ms=3.8, color=col, capsize=1.2, lw=0.8, zorder=3,
                            mfc=col if m != "oracle" else "white", label=l)
            handles.setdefault(l, h)
    ax.set_yticks(range(len(cells)), [c[2] for c in cells][::-1], fontsize=6.3 if j == 0 else 0)
    if j:
        ax.tick_params(axis="y", length=0, labelleft=False)
    ax.set_xlim(0, 1.03)
    ax.set_ylim(-0.6, len(cells) - 0.4)
    ax.set_xlabel("post-update accuracy")
    ax.set_title(("A   " if j == 0 else "B   ") + rname, loc="left", fontweight="bold")
    ax.grid(axis="x", color="#EEEEEE", lw=0.6)
    ax.set_axisbelow(True)
ax = fig.add_subplot(gs[0, 2])
ax.plot([0.4, 1.0], [0.4, 1.0], color="#BBBBBB", lw=0.8, ls="--", zorder=1)
ax.text(0.58, 0.67, "structural = stale", rotation=38, fontsize=5.6, color="#777777")
for reader, rname in READERS:
    mk = {"Luna": "o", "DeepSeek": "s"}[rname]
    d = C[(C.family == "depth") & (C.tag.isna()) & (C.reader == reader) & (C.arm == "llm") & (C.scope.str.match(r"D\d$"))]
    ax.scatter(d.cov_struct, d.cov_stale, marker=mk, s=16, color=ARM_COLOR["llm"], edgecolor="white", lw=0.4, zorder=3,
               label=f"controlled D1-5, {rname}")
    p = S[(S.reader == rname) & (S.method == "llm")]
    ax.scatter(p.cov_struct, p.cov_stale, marker=mk, s=16, facecolor="white", edgecolor="#333333", lw=0.8, zorder=3, label=f"public cells, {rname}")
ax.set_xlim(0.4, 1.02)
ax.set_ylim(0.4, 1.04)
ax.set_xlabel("structural coverage (LLM)")
ax.set_ylabel("stale-state coverage (LLM)")
ax.set_title("C   Separation needs redundancy", loc="left", fontweight="bold")
ax.legend(frameon=False, fontsize=5.6, loc="lower right", handletextpad=0.2)
fig.legend(list(handles.values()), list(handles.keys()), loc="lower left", ncol=4, frameon=False, bbox_to_anchor=(0.06, -0.14), fontsize=6.5)
T = S[S.method.isin(["OFF", "S0", "oracle", "llm", "matched:0", "conservative"])]
save_rev(fig, "fig_public_llm", T)
print(T[T.method == "llm"][["split", "order", "reader", "accuracy", "cov_struct", "cov_stale"]].round(3).to_string())
