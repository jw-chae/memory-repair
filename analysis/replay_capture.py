"""Cache-only replay of the logged LLM-attribution depth runs (NO network: CompatReader._call is patched to raise).
Reproduces each trajectory through the real code path (reader answers and DeepSeek attributor outputs served from the
caches), checks that every replayed formation matches the log (answer, true parents, observed parents), and captures
  * the exact attributor prompt (system, user) of every formation -> runs/attr_inputs_depth.jsonl
  * rendered reader prompts for one example episode             -> prompt_release/examples/
usage: python analysis/replay_capture.py [--seeds 0-49] [--example ep0000:3]"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import compat_reader  # noqa: E402
import provenance  # noqa: E402
from attributor import make_attributor  # noqa: E402
from compat_reader import CompatReader  # noqa: E402
from lifecycle import Condition, Episode  # noqa: E402


class Miss(Exception):
    pass


def no_net(self, *a, **k):
    raise Miss("network call attempted during cache-only replay")


compat_reader.CompatReader._call = no_net

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", default="0-49")
ap.add_argument("--example", default="ep0000:3")
a = ap.parse_args()
lo, hi = map(int, a.seeds.split("-"))
ex_ep, ex_D = a.example.split(":")
cfgs = yaml.safe_load((ROOT / "configs" / "second_reader.yaml").read_text())
_, A = make_attributor("deepseek")
logged = defaultdict(dict)
for reader in ["luna_api", "deepseek"]:
    for line in open(ROOT / "runs" / "raw" / f"v04_depth_{reader}" / "calls.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if "prov=llm" in r["condition"] and r.get("derived_mem_id"):
            logged[(reader, r["episode_id"], r["depth"])][r["derived_mem_id"]] = r

CAP = {}
orig_llm = provenance.llm_parents


def cap_llm(ep, dm, node):
    real_ask = A.ask

    def ask(s, u):
        out = real_ask(s, u)
        CAP["cur"].append({"derived_mem_id": dm.mem_id, "node_id": node["node_id"], "level": node["level"], "t": dm.created_t,
                           "system": s, "user": u, "deepseek_raw": out.get("raw"), "deepseek_status": out.get("status")})
        return out
    A.ask = ask
    try:
        return orig_llm(ep, dm, node)
    finally:
        A.ask = real_ask


provenance.llm_parents = cap_llm
provenance.configure_attributor(A)
out_f = open(ROOT / "runs" / "attr_inputs_depth.jsonl", "w", encoding="utf-8")
ex_dir = ROOT / "prompt_release" / "examples"
ex_dir.mkdir(parents=True, exist_ok=True)
stats = defaultdict(int)
for reader in ["luna_api", "deepseek"]:
    cfg = cfgs[reader]
    R = CompatReader(cfg, ROOT / "runs" / f"cache_second_{reader}_{cfg['model']}.jsonl")
    reader_prompts = []

    def rd(ctx, R=R):
        from reader import render
        s, u = render(ctx)
        reader_prompts.append({"t": ctx["t"], "node_id": ctx["node"]["node_id"], "level": ctx["node"]["level"], "system": s, "user": u})
        return R(ctx)
    for s in range(lo, hi + 1):
        for D in range(1, 6):
            ep = json.loads((ROOT / "data" / "depth_episodes" / f"ep{s:04d}_D{D}_low.json").read_text())
            CAP["cur"] = []
            reader_prompts.clear()
            recs = []
            try:
                Episode(ep, Condition("low", "spread", True, 20, "S4G", k=2, prov="llm:deepseek"), rd, logger=recs.append).run()
            except Miss as e:
                stats["miss"] += 1
                print("MISS", reader, ep["episode_id"], D, e)
                continue
            L = logged[(reader, ep["episode_id"], D)]
            form = {r["derived_mem_id"]: r for r in recs if r.get("derived_mem_id")}
            same = set(form) == set(L) and all(
                form[k]["parsed_answer"] == L[k]["parsed_answer"] and form[k]["true_parents"] == L[k]["true_parents"]
                and sorted(form[k]["obs_parents"]) == sorted(L[k]["obs_parents"]) for k in form)
            stats["match" if same else "mismatch"] += 1
            if not same:
                print("MISMATCH", reader, ep["episode_id"], D)
                continue
            for c in CAP["cur"]:
                out_f.write(json.dumps({"reader": reader, "episode_id": ep["episode_id"], "depth": D, **c}) + "\n")
                stats["attr_inputs"] += 1
            if reader == "luna_api" and ep["episode_id"] == ex_ep and D == int(ex_D):
                (ex_dir / f"reader_prompts_{ex_ep}_D{ex_D}_luna.jsonl").write_text(
                    "\n".join(json.dumps(p, ensure_ascii=False) for p in reader_prompts), encoding="utf-8")
                (ex_dir / f"attributor_prompts_{ex_ep}_D{ex_D}_luna.jsonl").write_text(
                    "\n".join(json.dumps(p, ensure_ascii=False) for p in CAP["cur"]), encoding="utf-8")
    print(reader, dict(stats), flush=True)
out_f.close()
print("final", dict(stats))
