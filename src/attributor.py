"""Single source of the P4 attributor configuration (configs/second_reader.yaml, key given by
ATTRIBUTOR env var or 'attributor_key' argument; default 'deepseek' = the original v0.3 setting)."""
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def make_attributor(key=None):
    from layerb import LBReader
    key = key or os.environ.get("ATTRIBUTOR", "deepseek")
    cfg = dict(yaml.safe_load((ROOT / "configs" / "second_reader.yaml").read_text())[key])
    cfg["response_format"] = "json_object"
    cache = ROOT / "runs" / ("cache_attr_deepseek-flash.jsonl" if key == "deepseek" else f"cache_attr_{key}.jsonl")
    return key, LBReader(cfg, cache)
