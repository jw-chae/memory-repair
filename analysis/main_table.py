"""Main reader x depth table and figure for the three-layer decomposition (LLM attribution, with matched-random and
rule baselines), merged with logged absolute post-repair errors. Inputs: analysis/review/stale_summary.csv,
analysis/verdict_depth_outcomes.csv. Outputs: analysis/review/main_table.{csv,md,tex}, figures/review/fig_three_layer.{pdf,png}"""
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
S = pd.read_csv(ROOT / "analysis" / "review" / "stale_summary.csv")
S = S[S.run == "depth"].copy()
S["depth"] = S.depth.astype(float).astype(int)
V = pd.read_csv(ROOT / "analysis" / "verdict_depth_outcomes.csv")
V = V[V.arm.isin(["llm:deepseek", "oracle"])]
rows = []
for (reader, D), g in S.groupby(["reader", "depth"]):
    L = g[g.prov == "llm"].iloc[0]
    R = g[g.prov == "rand"].iloc[0]
    v = V[(V.reader == reader) & (V.depth == D)].set_index("arm")
    rows.append({"reader": reader, "D": D,
                 "struct": (L.cov_struct, L.cov_struct_lo, L.cov_struct_hi),
                 "sens": (L.cov_sens, L.cov_sens_lo, L.cov_sens_hi),
                 "stale": (L.cov_stale, L.cov_stale_lo, L.cov_stale_hi),
                 "residual": (L.residual_stale, L.residual_stale_lo, L.residual_stale_hi),
                 "rand_stale": (R.cov_stale, R.cov_stale_lo, R.cov_stale_hi),
                 "rand_residual": (R.residual_stale, R.residual_stale_lo, R.residual_stale_hi),
                 "err_llm": (v.loc["llm:deepseek", "post_repair_errors"], v.loc["llm:deepseek", "err_lo"], v.loc["llm:deepseek", "err_hi"]),
                 "err_oracle": (v.loc["oracle", "post_repair_errors"], v.loc["oracle", "err_lo"], v.loc["oracle", "err_hi"]),
                 "err_no_repair": v.loc["llm:deepseek", "no_repair_errors"]})
T = pd.DataFrame(rows)
f = lambda t: f"{t[0]:.2f} [{t[1]:.2f}, {t[2]:.2f}]"  # noqa: E731
cols = ["struct", "sens", "stale", "residual", "rand_stale", "rand_residual", "err_llm", "err_oracle"]
out = T[["reader", "D"]].copy()
for c in cols:
    out[c] = T[c].map(f)
out["err_no_repair"] = T.err_no_repair.round(2)
(ROOT / "analysis" / "review").mkdir(parents=True, exist_ok=True)
out.to_csv(ROOT / "analysis" / "review" / "main_table.csv", index=False)
(ROOT / "analysis" / "review" / "main_table.md").write_text(out.to_markdown(index=False), encoding="utf-8")
names = {"luna_api": "Luna", "deepseek": "DeepSeek"}
tex = ["\\begin{tabular}{llcccccc}", "\\toprule",
       "Reader & $D$ & Struct.\\ cov. & Sens.\\ cov. & Stale cov. & Residual stale & Rand.\\ stale cov. & Post-repair err.\\ (oracle) \\\\", "\\midrule"]
for _, r in T.iterrows():
    tex.append(f"{names[r.reader]} & {r.D} & {f(r.struct)} & {f(r.sens)} & {f(r.stale)} & {f(r.residual)} & {f(r.rand_stale)} & "
               f"{r.err_llm[0]:.2f} ({r.err_oracle[0]:.2f}) \\\\")
tex += ["\\bottomrule", "\\end{tabular}"]
(ROOT / "analysis" / "review" / "main_table.tex").write_text("\n".join(tex), encoding="utf-8")
print(out.to_markdown(index=False))

fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
for ax, reader in zip(axes, ["luna_api", "deepseek"]):
    g = T[T.reader == reader].sort_values("D")
    for k, lab, st in [("struct", "LLM · structural descendants", "-o"), ("sens", "LLM · update-sensitive (audit-time)", "-^"),
                       ("stale", "LLM · actually stale stored states", "-s"), ("rand_stale", "matched random · stale stored states", "--s")]:
        y = g[k].map(lambda t: t[0]); lo = g[k].map(lambda t: t[1]); hi = g[k].map(lambda t: t[2])
        ax.errorbar(g.D, y, yerr=[y - lo, hi - y], fmt=st, capsize=2, ms=4, label=lab)
    ax.set_title(f"reader: {names[reader]}")
    ax.set_xlabel("derivation depth D")
    ax.set_xticks(range(1, 6))
axes[0].set_ylabel("coverage by repair (95% CI)")
axes[0].set_ylim(0.4, 1.03)
axes[1].legend(fontsize=7, loc="lower left")
fig.tight_layout()
(ROOT / "figures" / "review").mkdir(parents=True, exist_ok=True)
for ext in ["pdf", "png"]:
    fig.savefig(ROOT / "figures" / "review" / f"fig_three_layer.{ext}", dpi=200)
