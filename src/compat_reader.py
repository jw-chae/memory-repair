"""Second-reader backend: direct OpenAI-compatible chat API (e.g. DeepSeek), no agent wrapper.

Uses the frozen reader.render() unchanged: identical system prompt + user prompt text as the
primary reader (the Codex-only suffix "Answer directly; do not run any commands." is a wrapper
instruction and is not sent). Separate cache file per model.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import time
from pathlib import Path

from reader import PROMPT_VERSION, Cache, load_env, render

ROOT = Path(__file__).resolve().parents[1]


def parse_answer(raw: str):
    txt = raw.strip()
    m = re.search(r"\{.*\}", txt, re.S)  # tolerate code fences / preambles
    try:
        p = json.loads(m.group(0) if m else txt)
    except Exception:
        m2 = re.search(r'"answer"\s*:\s*"(YES|NO)"', txt, re.I)  # truncated JSON: answer field is first
        if m2:
            return {"truncated": True}, m2.group(1).upper(), True
        return {}, "INVALID", False
    a = str(p.get("answer", "")).strip().upper()
    ok = a in ("YES", "NO")
    return p, (a if ok else "INVALID"), ok


class CompatReader:
    def __init__(self, cfg: dict, cache_path: Path):
        load_env()
        from openai import OpenAI
        key = os.environ.get(cfg["api_key_env"])
        if not key:
            raise SystemExit(f"{cfg['api_key_env']} not set in .env")
        # gzip only: local httpx/brotli version mismatch breaks br/zstd decoding
        # 900 s per request: hung connections (observed up to 2,430 s) are retried instead of stalling a cell; long 32k rescues still fit
        self.client = OpenAI(api_key=key, base_url=cfg["base_url"], default_headers={"Accept-Encoding": "gzip"}, timeout=900, max_retries=0)
        self.cfg, self.cache = cfg, Cache(cache_path)
        keys = ["base_url", "model", "temperature", "max_tokens", "response_format"]
        if cfg.get("reasoning_effort"):  # added only when set, so earlier readers' cache keys are unchanged
            keys.append("reasoning_effort")
        if cfg.get("extra_body"):
            keys.append("extra_body")
        self.settings = json.dumps({k: cfg.get(k) for k in keys}, sort_keys=True)

    def _call(self, sys_prompt, user, max_tokens=None):
        kw = dict(model=self.cfg["model"], messages=[{"role": "system", "content": sys_prompt},
                                                     {"role": "user", "content": user}])
        if self.cfg.get("temperature") is not None:
            kw["temperature"] = self.cfg["temperature"]
        if self.cfg.get("reasoning_effort"):
            kw["reasoning_effort"] = self.cfg["reasoning_effort"]
        cap = max_tokens or self.cfg.get("max_tokens")
        if cap:
            kw[self.cfg.get("max_tokens_param", "max_tokens")] = cap
        if self.cfg.get("extra_body"):
            kw["extra_body"] = self.cfg["extra_body"]
        if self.cfg.get("response_format") == "json_object":
            kw["response_format"] = {"type": "json_object"}
        elif self.cfg.get("response_format") == "json_schema":  # same strict schema Codex --output-schema used
            from reader import SCHEMA
            kw["response_format"] = {"type": "json_schema", "json_schema": SCHEMA}
        last = None
        for attempt in range(8):
            try:
                t0 = time.time()
                r = self.client.chat.completions.create(**kw)
                return {"raw": r.choices[0].message.content or "", "finish_reason": r.choices[0].finish_reason,
                        "model_returned": r.model, "usage": r.usage.model_dump() if r.usage else None,
                        "max_tokens_used": cap, "latency_s": round(time.time() - t0, 3)}
            except Exception as e:
                last = e
                time.sleep(min(90, 3 * 2 ** attempt + random.random()))
        raise RuntimeError(f"API call failed: {last}")

    def get_or_call(self, key, sys_prompt, user):
        """Cached answer if valid; otherwise one call at the base budget (new prompts) or a single rescue
        call at retry_max_tokens (genuine truncation/malformed output), never retried again once marked
        unresolved. Returns (entry, cache_hit, status) with status in ok_first | rescued | unresolved."""
        from reader import raw_valid
        rescue_cap = self.cfg.get("retry_max_tokens")
        with self.cache.key_lock(key):
            hit = self.cache.get(key)
            if hit is not None and (raw_valid(hit) or hit.get("unresolved") or not rescue_cap):
                status = "ok_first" if raw_valid(hit) and not hit.get("rescued") else (
                    "rescued" if raw_valid(hit) else "unresolved")
                return hit, True, status
            first = hit
            if first is None:
                first = {"key": key, **self._call(sys_prompt, user)}
                if raw_valid(first) or not rescue_cap:
                    self.cache.put(key, first)
                    return first, False, "ok_first" if raw_valid(first) else "unresolved"
            # genuine failure at the base budget -> single rescue at the large budget
            second = {"key": key, **self._call(sys_prompt, user, max_tokens=rescue_cap), "rescued": True,
                      "first_attempt": {"usage": first.get("usage"), "finish_reason": first.get("finish_reason"),
                                        "raw_empty": not (first.get("raw") or "").strip()}}
            if not raw_valid(second):
                second["unresolved"] = True
            self.cache.put(key, second)
            return second, False, "rescued" if raw_valid(second) else "unresolved"

    def __call__(self, ctx) -> dict:
        sys_prompt, user = render(ctx)
        key = hashlib.sha256((self.settings + sys_prompt + user).encode()).hexdigest()
        hit, cached, status = self.get_or_call(key, sys_prompt, user)
        p, ans, ok = parse_answer(hit["raw"])
        if not ok:
            ans = "INVALID"  # never default to a valid label; scored as incorrect and counted separately
        return {"answer": ans, "confidence": p.get("confidence"), "used_memory_ids": p.get("used_memory_ids"),
                "parse_ok": ok, "raw_output": hit["raw"], "cache_hit": cached, "model": self.cfg["model"],
                "model_returned": hit.get("model_returned"), "provider": self.cfg["provider"],
                "prompt_version": PROMPT_VERSION + {"visible": "_readaware", "visible_neutral": "_visneutral"}.get(ctx["prov"], ""),
                "usage": hit.get("usage"), "latency_s": hit.get("latency_s"),
                "question": user.split("\n")[1], "prompt_hash": key[:16], "call_status": status,
                "finish_reason": hit.get("finish_reason")}
