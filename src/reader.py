"""LLM reader: prompt rendering, frozen-model API call, response cache.

Cache key = sha256(model settings + system prompt + user prompt). Identical inputs
(e.g. the first L1 query in write-back OFF vs ON) therefore receive the identical
response, which removes generation noise from paired comparisons. Cache hits are
flagged in the log.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import threading
import time
from pathlib import Path

import yaml

from lifecycle import derived_text, l1_rule_text, l2_rule_text, root_text

ROOT = Path(__file__).resolve().parents[1]
PROMPT_VERSION = "v1"


def load_env():
    p = ROOT / ".env"
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _order_key(ep_id: str, node_id: str, mid: str) -> str:
    return hashlib.md5(f"{ep_id}|{node_id}|{mid}".encode()).hexdigest()


def render(ctx) -> tuple[str, str]:
    n, roots, nodes = ctx["node"], ctx["roots"], ctx["nodes"]
    visible = ctx["prov"] in ("visible", "visible_neutral")
    sys_prompt = (ROOT / "prompts" / {"visible": "read_aware_v1.txt", "visible_neutral": "visible_neutral_v1.txt",
                                      "hidden": "reader_v1.txt"}[ctx["prov"]]).read_text()
    order = ctx.get("order", "hash")          # hash | roots_first | derived_first (Phase A)
    style = ctx.get("derived_style", "self")  # self | external (Phase A authority control)
    lines = []
    for m in ctx["memories"]:
        if m.kind == "root":
            r = roots[m.ref]
            txt = root_text(r, m.value)
            if visible:
                g, b = ctx["src_record"][r["source"]]
                st = {"unverified": "UNVERIFIED", "verified": "VERIFIED by audit",
                      "corrected": "CORRECTED BY AUDIT (original claim was refuted; value shown is the audited value)"}[m.status]
                txt = (f"(source {r['source']}; source audit record so far: {g} confirmed, {b} refuted; "
                       f"this claim: {st}; recorded t={m.created_t}) " + txt)
        else:
            txt = derived_text(nodes[m.ref], m.value)
            if getattr(m, "state", "committed") == "provisional":  # only reachable under S7S
                txt = txt.replace("Derived fact:", "Provisional derived fact (unconfirmed; depends on claims not yet audited):")
            if style == "external":
                txt = txt.replace("Derived fact:", "External analyst report:")
            if visible and ctx.get("lineage", "oracle") == "oracle":
                txt = f"(derived at t={m.created_t} from {', '.join(m.parents)}) " + txt
            elif visible:  # Phase 4 provenance loss: lineage discarded after write-back
                txt = f"(derived at t={m.created_t}; lineage unavailable) " + txt
        grp = {"hash": "", "roots_first": "1" if m.kind == "root" else "3",
               "derived_first": "2" if m.kind == "root" else "1"}[order]
        lines.append((grp + _order_key(ctx["episode"]["episode_id"], n["node_id"], m.mem_id), m.mem_id, txt))
    for b in ctx["distractors"]:
        txt = f"{b['entity']} {b['attr']} is {b['value']}."
        if visible:
            txt = "(source: background registry; VERIFIED) " + txt
        grp = {"hash": "", "roots_first": "2", "derived_first": "3"}[order]
        lines.append((grp + _order_key(ctx["episode"]["episode_id"], n["node_id"], b["bg_id"]), b["bg_id"], txt))
    lines.sort()
    if n["level"] == 1:
        q = f"Question: is {n['name']}({n['subject']}) YES or NO?"
        rules = "Decision rule:\n- " + l1_rule_text(n, roots)
    else:
        q = f"Question: is {n['name']}({n['subject']}) YES or NO?"
        rules = "Decision rules:\n- " + l2_rule_text(n, nodes) + "".join(
            "\n- " + (l1_rule_text(nodes[p], roots) if nodes[p]["level"] == 1 else l2_rule_text(nodes[p], nodes))
            for p in n["parents"])
    mem = "\n".join(f"[{mid}] {txt}" for _, mid, txt in lines) or "(no relevant memories)"
    user = f"Current time: t={ctx['t']}\n{q}\n{rules}\n\nMemory entries:\n{mem}"
    return sys_prompt, user


SCHEMA = {
    "name": "reader_answer", "strict": True,
    "schema": {"type": "object", "additionalProperties": False,
               "required": ["answer", "confidence", "used_memory_ids"],
               "properties": {"answer": {"type": "string", "enum": ["YES", "NO"]},
                              "confidence": {"type": "number"},
                              "used_memory_ids": {"type": "array", "items": {"type": "string"}}}},
}


def raw_valid(o) -> bool:
    """A cached response is valid if it has non-empty content that parses as a JSON object and was not cut
    off by the output budget (finish_reason == 'length'). Entries written before finish_reason was logged
    are judged by content only."""
    if o is None:
        return False
    raw = o.get("raw") or ""
    if not raw.strip() or o.get("finish_reason") == "length":
        return False
    import re as _re
    m = _re.search(r"\{.*\}", raw, _re.S)
    try:
        json.loads(m.group(0) if m else raw)
        return True
    except Exception:
        return False


def _rank(o) -> int:  # valid > explicitly unresolved after rescue > invalid
    return 2 if raw_valid(o) else (1 if o.get("unresolved") else 0)


class _FileLock:
    """Inter-process lock around one cache append (Windows msvcrt; no-op fallback elsewhere)."""

    def __init__(self, path):
        self.path = path

    def __enter__(self):
        self.f = open(self.path, "a+b")
        try:
            import msvcrt
            self.f.seek(0)
            while True:
                try:
                    msvcrt.locking(self.f.fileno(), msvcrt.LK_LOCK, 1)
                    break
                except OSError:
                    continue
        except ImportError:
            pass
        return self

    def __exit__(self, *a):
        try:
            import msvcrt
            self.f.seek(0)
            msvcrt.locking(self.f.fileno(), msvcrt.LK_UNLCK, 1)
        except ImportError:
            pass
        self.f.close()


class Cache:
    def __init__(self, path: Path):
        self.path, self.lock, self.d = path, threading.Lock(), {}
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    try:  # tolerate lines interleaved by concurrent writers (entry is simply re-queried)
                        o = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    prev = self.d.get(o["key"])
                    # first answer wins, except that a rescued (valid) or explicitly unresolved entry
                    # replaces a truncated/malformed one
                    if prev is None or _rank(o) > _rank(prev):
                        self.d[o["key"]] = o
        self.fh = open(path, "a", encoding="utf-8")

    def get(self, k):
        return self.d.get(k)

    def key_lock(self, k):
        """Per-prompt lock so concurrent identical prompts produce one call (first answer wins)."""
        with self.lock:
            if not hasattr(self, "_klocks"):
                self._klocks = {}
            return self._klocks.setdefault(k, threading.Lock())

    def put(self, k, o):
        with self.lock:
            self.d[k] = o
            with _FileLock(str(self.path) + ".lock"):  # several runner processes may share one cache file
                self.fh.write(json.dumps(o) + "\n")
                self.fh.flush()


class OpenAIReader:
    def __init__(self, cfg: dict, cache_path: Path):
        load_env()
        from openai import OpenAI
        self.client = OpenAI()
        self.cfg = cfg
        self.cache = Cache(cache_path)
        self.settings = json.dumps({k: cfg.get(k) for k in
                                    ("model", "temperature", "reasoning_effort", "max_tokens", "seed")},
                                   sort_keys=True)

    def _call(self, sys_prompt, user):
        kw = dict(model=self.cfg["model"], messages=[{"role": "system", "content": sys_prompt},
                                                     {"role": "user", "content": user}],
                  response_format={"type": "json_schema", "json_schema": SCHEMA})
        if self.cfg.get("temperature") is not None:
            kw["temperature"] = self.cfg["temperature"]
        if self.cfg.get("reasoning_effort"):
            kw["reasoning_effort"] = self.cfg["reasoning_effort"]
        if self.cfg.get("max_tokens"):
            kw["max_completion_tokens"] = self.cfg["max_tokens"]
        if self.cfg.get("seed") is not None:
            kw["seed"] = self.cfg["seed"]
        for attempt in range(8):
            try:
                return self.client.chat.completions.create(**kw)
            except Exception as e:  # rate limits / transient
                if attempt == 7:
                    raise
                time.sleep(min(60, 2 ** attempt + random.random()))

    def __call__(self, ctx) -> dict:
        sys_prompt, user = render(ctx)
        key = hashlib.sha256((self.settings + sys_prompt + user).encode()).hexdigest()
        hit = self.cache.get(key)
        cached = hit is not None
        if not cached:
            t0 = time.time()
            resp = self._call(sys_prompt, user)
            raw = resp.choices[0].message.content
            hit = {"key": key, "raw": raw, "model_returned": resp.model,
                   "usage": resp.usage.model_dump() if resp.usage else None,
                   "latency_s": round(time.time() - t0, 3)}
            self.cache.put(key, hit)
        try:
            p = json.loads(hit["raw"])
            ans = p["answer"] if p.get("answer") in ("YES", "NO") else "NO"
            parse_ok = p.get("answer") in ("YES", "NO")
        except Exception:
            p, ans, parse_ok = {}, "NO", False
        return {"answer": ans, "confidence": p.get("confidence"),
                "used_memory_ids": p.get("used_memory_ids"), "parse_ok": parse_ok,
                "raw_output": hit["raw"], "cache_hit": cached, "model": self.cfg["model"],
                "model_returned": hit.get("model_returned"), "provider": self.cfg.get("provider", "openai"),
                "prompt_version": PROMPT_VERSION + {"visible": "_readaware", "visible_neutral": "_visneutral"}.get(ctx["prov"], ""),
                "usage": hit.get("usage"), "latency_s": hit.get("latency_s"),
                "question": user.split("\n")[1], "prompt_hash": key[:16]}


class CodexReader(OpenAIReader):
    """Calls the model through the Codex CLI (`codex exec`) with a logged-in Codex CLI session.
    Codex prepends its own fixed agent instructions (~12k tokens); they are identical for
    every condition. The study's system prompt is sent as the first block of the user turn.
    Temperature/seed are not exposed by Codex; generation variance is measured separately."""

    def __init__(self, cfg: dict, cache_path: Path):
        import subprocess
        self.cfg, self.cache = cfg, Cache(cache_path)
        self.exe = str(ROOT / cfg["codex_exe"])
        self.cwd = ROOT / "tools" / "empty_cwd"
        self.cwd.mkdir(parents=True, exist_ok=True)
        self.schema_path = str(ROOT / "tools" / "reader_schema.json")
        Path(self.schema_path).write_text(json.dumps(SCHEMA["schema"]))
        ver = subprocess.run([self.exe, "--version"], capture_output=True, text=True).stdout.strip()
        self.cfg["codex_version"] = ver
        self.settings = json.dumps({k: cfg.get(k) for k in ("backend", "model", "reasoning_effort")},
                                   sort_keys=True)

    def _call(self, sys_prompt, user):
        import subprocess
        prompt = f"<instructions>\n{sys_prompt}</instructions>\n\n{user}\n\nAnswer directly; do not run any commands."
        cmd = [self.exe, "exec", "-m", self.cfg["model"], "-c",
               f"model_reasoning_effort={self.cfg['reasoning_effort']}", "-s", "read-only",
               "--ephemeral", "--skip-git-repo-check", "--ignore-user-config", "--ignore-rules",
               "-C", str(self.cwd), "--output-schema", self.schema_path, "--json", "-"]
        last_err = None
        for attempt in range(8):
            try:
                p = subprocess.run(cmd, input=prompt, capture_output=True, text=True,
                                   encoding="utf-8", timeout=300)
                msg, usage, n_tools, err = None, None, 0, None
                for line in p.stdout.splitlines():
                    try:
                        ev = json.loads(line)
                    except Exception:
                        continue
                    it = ev.get("item", {})
                    if ev.get("type") == "item.completed" and it.get("type") == "agent_message":
                        msg = it.get("text")
                    elif ev.get("type") == "item.completed" and it.get("type") not in ("agent_message", "error", "reasoning"):
                        n_tools += 1
                    elif ev.get("type") == "turn.completed":
                        usage = ev.get("usage")
                    elif ev.get("type") in ("turn.failed", "error"):
                        err = line
                if msg is not None:
                    return {"raw": msg, "usage": usage, "n_tool_items": n_tools}
                last_err = err or p.stderr[-500:]
            except subprocess.TimeoutExpired as e:
                last_err = str(e)
            time.sleep(min(120, 5 * 2 ** attempt + random.random()))
        raise RuntimeError(f"codex exec failed: {last_err}")

    def __call__(self, ctx) -> dict:
        sys_prompt, user = render(ctx)
        key = hashlib.sha256((self.settings + sys_prompt + user).encode()).hexdigest()
        with self.cache.key_lock(key):
            hit = self.cache.get(key)
            cached = hit is not None
            if not cached:
                t0 = time.time()
                r = self._call(sys_prompt, user)
                hit = {"key": key, "raw": r["raw"], "model_returned": self.cfg["model"], "usage": r["usage"],
                       "n_tool_items": r["n_tool_items"], "latency_s": round(time.time() - t0, 3)}
                self.cache.put(key, hit)
        try:
            p = json.loads(hit["raw"])
            parse_ok = p.get("answer") in ("YES", "NO")
            ans = p["answer"] if parse_ok else "NO"
        except Exception:
            p, ans, parse_ok = {}, "NO", False
        return {"answer": ans, "confidence": p.get("confidence"),
                "used_memory_ids": p.get("used_memory_ids"), "parse_ok": parse_ok,
                "raw_output": hit["raw"], "cache_hit": cached, "model": self.cfg["model"],
                "provider": "openai-via-codex-cli", "backend_version": self.cfg.get("codex_version"),
                "reasoning_effort": self.cfg["reasoning_effort"],
                "prompt_version": PROMPT_VERSION + {"visible": "_readaware", "visible_neutral": "_visneutral"}.get(ctx["prov"], ""),
                "usage": hit.get("usage"), "n_tool_items": hit.get("n_tool_items"),
                "latency_s": hit.get("latency_s"), "question": user.split("\n")[1],
                "prompt_hash": key[:16]}


def make_reader(name: str, cache_dir: Path):
    cfg = load_model_cfg(name)
    cls = CodexReader if cfg.get("backend") == "codex" else OpenAIReader
    return cfg, cls(cfg, cache_dir / f"cache_{name}_{cfg['model']}.jsonl")


def load_model_cfg(name: str) -> dict:
    cfgs = yaml.safe_load((ROOT / "configs" / "models.yaml").read_text())
    return cfgs[name]
