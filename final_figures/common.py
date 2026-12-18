"""Shared helpers for the final figure package. Every number is computed from result files; nothing is typed in.
Error bars: episode-cluster PAIRED bootstrap 95% CI -- one set of resampled cluster indices per (reader, cell) is shared
by every series/provenance/arm drawn in that cell, so between-series differences are paired."""
import json
import zlib
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FF = ROOT / "final_figures"
PAR = ROOT / "runs" / "parsed"
REV = ROOT / "analysis" / "review"
NB = 4000
SEED = 20260925

READERS = [("luna_api", "Luna"), ("deepseek", "DeepSeek")]
READER_NAME = dict(READERS)
READER_FULL = {"luna_api": "gpt-5.6-luna", "deepseek": "deepseek-flash"}
C_OBJ = {"struct": "#4C72B0", "sens": "#DD8452", "stale": "#55A868"}
OBJ_LABEL = {"struct": "structural descendants", "sens": "audit-time update-sensitive", "stale": "actually stale stored states"}
C_PROV = {"oracle": "#333333", "llm": "#1B9E77", "value": "#A6D854", "rule": "#7570B3", "rand": "#D95F02"}
PROV_LABEL = {"oracle": "Oracle structural (G*)", "llm": "LLM material-support", "value": "Value-agreement support", "rule": "Rule-based but-for", "rand": "Matched random (200 graphs)"}
C_ARM = {"OFF": "#7F7F7F", "S0": "#C44E52", "S4": "#4C72B0", "S4R": "#64B5CD"}
ARM_LABEL = {"OFF": "no write-back (OFF)", "S0": "stale intermediate retained (S0)", "S4": "closure repair (S4)",
             "S4R": "closure repair + re-derive (S4R)"}

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                     "svg.fonttype": "none", "font.family": "DejaVu Sans"})


def boot_idx(n_clusters, key):
    rng = np.random.default_rng([SEED, zlib.crc32(key.encode())])
    return rng.integers(0, n_clusters, (NB, n_clusters))


def ratio(num, den, idx):
    """sum-ratio estimate and paired-bootstrap CI (num, den: per-cluster arrays aligned with idx)"""
    num, den = np.asarray(num, float), np.asarray(den, float)
    est = num.sum() / den.sum() if den.sum() else np.nan
    d = den[idx].sum(1)
    bs = np.where(d > 0, num[idx].sum(1) / np.where(d > 0, d, 1), np.nan)
    return est, np.nanpercentile(bs, 2.5), np.nanpercentile(bs, 97.5)


def mean(v, idx):
    v = np.asarray(v, float)
    bs = v[idx].mean(1)
    return v.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def save(fig, folder, name, table=None, meta=None):
    out = FF / folder
    out.mkdir(parents=True, exist_ok=True)
    for ext in ["pdf", "svg"]:
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight")
    fig.savefig(out / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    if table is not None:
        table.to_csv(out / f"{name}.csv", index=False)
    if meta is not None:
        (out / f"{name}.meta.json").write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")


def ci_err(y, lo, hi):
    y, lo, hi = np.asarray(y, float), np.asarray(lo, float), np.asarray(hi, float)
    return [np.clip(y - lo, 0, None), np.clip(hi - y, 0, None)]


def stale_counts():
    """per-episode replay counts (analysis/stale_decomposition.py) -> clusters = episode_id"""
    E = pd.read_csv(REV / "stale_episode_counts.csv").fillna(0)
    E["depth"] = E.depth.astype(str).str.replace(".0", "", regex=False)
    return E


def public_units(split, order):
    units = json.loads((ROOT / "data" / "public" / "layerb_units" / f"units_{split}_{order}.json").read_text(encoding="utf-8"))
    return {u["unit_id"]: any(o != f for (_, o), (_, f) in zip(u["old_path"][:-1], u["final_path"][:-1])) for u in units}


def public_wide(split, order, reader):
    df = pd.read_csv(PAR / f"layerb_{split.replace('_', '')}_{reader}_{order}.csv")
    W = df.drop_duplicates(["unit_id", "strategy"]).pivot(index="unit_id", columns="strategy", values="probe_correct").astype(float)
    stored = df[df.strategy == "S0"].drop_duplicates("unit_id").set_index("unit_id").probe_stale_shown.astype(bool)
    return W, stored


def public_cells(split, order, reader, validity="design", arms=("OFF", "S0", "S4", "S4R")):
    """per-arm accuracy by intermediate validity + interaction (S0-OFF|invalid) - (S0-OFF|valid); unit-cluster paired
    bootstrap (the unit is the independent cluster in the public benchmark; one index set shared by all arms/classes)"""
    W, stored = public_wide(split, order, reader)
    lab = pd.Series(public_units(split, order)) if validity == "design" else stored
    inv = lab.reindex(W.index).fillna(False).astype(bool).values
    idx = boot_idx(len(W), f"public|{split}|{order}|{reader}|{validity}")
    rows = []
    for arm in arms:
        v = W[arm].values
        for cls, m in [("valid", ~inv), ("invalid", inv)]:
            num, den = np.where(m, v, 0), m.astype(float)
            e, lo, hi = ratio(num, den, idx)
            rows.append({"split": split, "order": order, "reader": READER_NAME[reader], "validity_label": validity,
                         "intermediate": cls, "arm": arm, "accuracy": e, "lo": lo, "hi": hi, "n_units": int(m.sum())})
    d = W["S0"].values - W["OFF"].values

    def inter(ix):
        a, b = inv[ix], ~inv[ix]
        return d[ix][a].mean() - d[ix][b].mean() if a.any() and b.any() else np.nan
    bs = np.array([inter(i) for i in idx])
    I = {"split": split, "order": order, "reader": READER_NAME[reader], "validity_label": validity, "n_valid": int((~inv).sum()),
         "n_invalid": int(inv.sum()), "interaction": inter(np.arange(len(d))), "int_lo": np.nanpercentile(bs, 2.5),
         "int_hi": np.nanpercentile(bs, 97.5),
         "S0_minus_OFF_invalid": d[inv].mean(), "S0_minus_OFF_valid": d[~inv].mean(),
         "discordant_OFFright_S0wrong_invalid": int(((W["OFF"].values == 1) & (W["S0"].values == 0) & inv).sum()),
         "discordant_S0right_OFFwrong_invalid": int(((W["OFF"].values == 0) & (W["S0"].values == 1) & inv).sum())}
    return pd.DataFrame(rows), I
