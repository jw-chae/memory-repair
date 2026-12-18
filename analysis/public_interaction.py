"""Public multi-hop validation as a 2x2: (no write-back OFF | stale write-back S0 [| closure repair S4R]) x
(stored intermediate stays valid | becomes invalid after the correction). NO API calls; parsed Layer B results.
Validity classes:
  design  some pre-correction intermediate hop differs from the post-correction path (unit metadata)
  stored  in the S0 arm, an invalid stored intermediate was actually shown at the probe (probe_stale_shown)
Interaction = (S0 - OFF | invalid) - (S0 - OFF | valid), unit bootstrap 95% CI.
Output: analysis/review/public_interaction.csv, .md"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "review"
OUT.mkdir(parents=True, exist_ok=True)
RNG = np.random.default_rng(3)
NB = 5000
rows = []
for split in ["mh_6k", "mh_32k"]:
    for order in ["reversed", "original"]:
        units = {u["unit_id"]: u for u in json.loads((ROOT / "data" / "public" / "layerb_units" / f"units_{split}_{order}.json").read_text(encoding="utf-8"))}
        design = {uid: any(o != f for (_, o), (_, f) in zip(u["old_path"][:-1], u["final_path"][:-1])) for uid, u in units.items()}
        for reader in ["luna_api", "deepseek"]:
            df = pd.read_csv(ROOT / "runs" / "parsed" / f"layerb_{split.replace('_', '')}_{reader}_{order}.csv")
            W = df.drop_duplicates(["unit_id", "strategy"]).pivot(index="unit_id", columns="strategy", values="probe_correct").astype(float)
            stored = df[df.strategy == "S0"].drop_duplicates("unit_id").set_index("unit_id").probe_stale_shown.astype(bool)
            for cls, lab in [("design", pd.Series(design)), ("stored", stored)]:
                inv = lab.reindex(W.index).fillna(False).astype(bool).values
                a, b = W.values, W.columns.tolist()
                off, s0, s4r = W["OFF"].values, W["S0"].values, W["S4R"].values
                d = s0 - off

                def stat(ix):
                    iv, vv = inv[ix], ~inv[ix]
                    return d[ix][iv].mean() - d[ix][vv].mean() if iv.any() and vv.any() else np.nan
                idx = RNG.integers(0, len(d), (NB, len(d)))
                bs = np.array([stat(i) for i in idx])
                r = {"split": split, "order": order, "reader": reader, "validity": cls, "n_valid": int((~inv).sum()), "n_invalid": int(inv.sum())}
                for nm, arr_ in [("OFF", off), ("S0", s0), ("S4R", s4r)]:
                    r[f"{nm}_valid"], r[f"{nm}_invalid"] = arr_[~inv].mean(), arr_[inv].mean()
                r["interaction"], r["int_lo"], r["int_hi"] = stat(np.arange(len(d))), np.nanpercentile(bs, 2.5), np.nanpercentile(bs, 97.5)
                rows.append(r)
T = pd.DataFrame(rows)
T.to_csv(OUT / "public_interaction.csv", index=False)
txt = "# Public multi-hop: write-back x intermediate validity (accuracy)\n\n" + T.round(3).to_markdown(index=False)
(OUT / "public_interaction.md").write_text(txt, encoding="utf-8")
print(txt)
