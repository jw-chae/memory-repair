"""MAIN Fig. 3 -- Public behavioral validity boundary. MemoryAgentBench FactConsolidation multi-hop (mh_6k),
reversed-order control (counterfactual first, real-world value as the correction; recomputed gold), latest rescored
parsed results. x: stored intermediate stays valid vs becomes invalid after the correction (unit metadata: some
pre-correction intermediate hop differs from the post-correction path). Lines: OFF / S0 / S4.
Sources: runs/parsed/layerb_mh6k_{luna_api,deepseek}_reversed.csv, data/public/layerb_units/units_mh_6k_reversed.json."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ARM_LABEL, C_ARM, READERS, ci_err, plt, public_cells, save  # noqa: E402
import pandas as pd  # noqa: E402

rows, inter = [], []
for reader, _ in READERS:
    r, i = public_cells("mh_6k", "reversed", reader)
    rows.append(r), inter.append(i)
T = pd.concat(rows)
I = pd.DataFrame(inter)
fig, axes = plt.subplots(1, 2, figsize=(5.4, 2.5), sharey=True)
for ax, (reader, rname) in zip(axes, READERS):
    for arm, off, mk in [("OFF", -0.06, "o"), ("S0", 0.0, "s"), ("S4", 0.06, "^")]:
        s = T[(T.reader == rname) & (T.arm == arm)].set_index("intermediate").loc[["valid", "invalid"]]
        ax.errorbar([0 + off, 1 + off], s.accuracy, yerr=ci_err(s.accuracy, s.lo, s.hi), color=C_ARM[arm], marker=mk, ms=4, lw=1.2,
                    capsize=1.5, label=ARM_LABEL[arm])
    i = I[I.reader == rname].iloc[0]
    ax.set_xticks([0, 1], [f"stays valid\n(n={i.n_valid})", f"becomes invalid\n(n={i.n_invalid})"])
    ax.set_xlim(-0.35, 1.35), ax.set_ylim(0, 1.05)
    ax.set_title(f"{rname}", loc="left", fontweight="bold")
    ax.text(0.5, 0.12, f"interaction {i.interaction:+.2f} [{i.int_lo:+.2f}, {i.int_hi:+.2f}]\n"
            f"invalid: OFF✓/S0✗ {i.discordant_OFFright_S0wrong_invalid} : {i.discordant_S0right_OFFwrong_invalid}",
            ha="center", fontsize=6.3, transform=ax.transData)
axes[0].set_ylabel("post-update accuracy")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.1), fontsize=6.3)
T = T.merge(I, on=["split", "order", "reader", "validity_label"], how="left")
meta = {"sources": ["runs/parsed/layerb_mh6k_luna_api_reversed.csv", "runs/parsed/layerb_mh6k_deepseek_reversed.csv (re-scored after the "
                    "invalid-answer fix)", "data/public/layerb_units/units_mh_6k_reversed.json"],
        "excluded": "none within the split; mh_32k and original order are in Appendix Fig. D",
        "n": "62 question units per reader (24 intermediate stays valid, 38 becomes invalid)",
        "ci": "unit-cluster paired bootstrap (4000 draws; one index set per reader shared by all arms and both validity classes)"}
save(fig, "main", "fig3_public_validity", T, meta)
print(I.round(3).to_string())
