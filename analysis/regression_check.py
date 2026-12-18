"""Cache-only regression: the patched lifecycle must reproduce the logged runs exactly (answers, G*, observed edges, prompts)
for arms that existed before the revision. No network: the client _call raises if a prompt is not cached."""
import json
import sys
from collections import defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import compat_reader  # noqa: E402
from attributor import make_attributor  # noqa: E402
from compat_reader import CompatReader  # noqa: E402
from generator import generate_base  # noqa: E402
from lifecycle import Condition, Episode  # noqa: E402
from provenance import configure_attributor  # noqa: E402


def no_net(self, *a, **k):
    raise RuntimeError("network call attempted")


compat_reader.CompatReader._call = no_net
cfgs = yaml.safe_load((ROOT / "configs" / "second_reader.yaml").read_text())
_, A = make_attributor("deepseek")
configure_attributor(A)
tot, bad = 0, 0
for reader in ["luna_api", "deepseek"]:
    R = CompatReader(cfgs[reader], ROOT / "runs" / f"cache_second_{reader}_{cfgs[reader]['model']}.jsonl")
    log = defaultdict(list)
    for line in open(ROOT / "runs" / "raw" / f"v04_depth_{reader}" / "calls.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if r["episode_id"] in ("ep0003", "ep0017"):
            log[(r["episode_id"], r["depth"], r["condition"])].append(r)
    for s in (3, 17):
        for D in (1, 3, 5):
            ep = json.loads((ROOT / "data" / "depth_episodes" / f"ep{s:04d}_D{D}_low.json").read_text())
            for c in [Condition("low", "spread", True, 20, "S0", k=2), Condition("low", "spread", True, 20, "S4G", k=2, prov="oracle"),
                      Condition("low", "spread", True, 20, "S4G", k=2, prov="llm:deepseek")]:
                recs = []
                Episode(ep, c, R, logger=recs.append).run()
                recs = [r for r in recs if not r.get("audit_event")]
                old = log[(ep["episode_id"], D, c.key())]
                tot += 1
                same = len(recs) == len(old) and all(
                    a["prompt_hash"] == b["prompt_hash"] and a["parsed_answer"] == b["parsed_answer"]
                    and a.get("true_parents") == b.get("true_parents") and sorted(a.get("obs_parents") or []) == sorted(b.get("obs_parents") or [])
                    for a, b in zip(recs, old))
                if not same:
                    bad += 1
                    print("MISMATCH", reader, ep["episode_id"], D, c.key(), len(recs), len(old))
print(f"runs compared: {tot}; mismatches: {bad}")
