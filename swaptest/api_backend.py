"""OpenAI-compatible chat-completions backend (OpenRouter).

The model receives the BFCL functions as native tools and the history as native messages. Its reply is converted
to the plain JSON call list that the parsers read, so every later rule (signature, scoring) is unchanged. The key is
read from the environment variable OPENROUTER_API_KEY. Token usage of every request goes to api_log.jsonl.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any


OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

GORILLA_TO_OPENAPI = {
    "integer": "integer", "number": "number", "float": "number", "string": "string",
    "boolean": "boolean", "bool": "boolean", "array": "array", "list": "array",
    "dict": "object", "object": "object", "tuple": "array", "any": "string",
    "byte": "integer", "short": "integer", "long": "integer", "double": "number",
    "char": "string", "ArrayList": "array", "Array": "array", "HashMap": "object",
    "Hashtable": "object", "Queue": "array", "Stack": "array", "Any": "string",
    "String": "string", "Bigint": "integer",
}


def _cast(properties: dict[str, Any]) -> dict[str, Any]:
    """BFCL's _cast_to_openai_type with GORILLA_TO_OPENAPI, applied recursively."""
    for key, value in properties.items():
        if "type" not in value:
            value["type"] = "string"
        else:
            t = value["type"]
            if t == "float":
                value["format"] = "float"
                value["description"] = value.get("description", "") + " This is a float type value."
            value["type"] = GORILLA_TO_OPENAPI.get(t, "string")
        if value["type"] in ("array", "object"):
            if "properties" in value:
                value["properties"] = _cast(value["properties"])
            elif "items" in value and isinstance(value["items"], dict):
                items = value["items"]
                items["type"] = GORILLA_TO_OPENAPI.get(items.get("type", "string"), "string")
                if items["type"] == "object" and "properties" in items:
                    items["properties"] = _cast(items["properties"])
                elif items["type"] == "array" and isinstance(items.get("items"), dict):
                    items["items"]["type"] = GORILLA_TO_OPENAPI.get(items["items"].get("type", "string"), "string")
    return properties


def convert_tools(functions: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """BFCL function docs -> OpenAI tools, plus a map from API-safe name back to the BFCL name."""
    tools, back = [], {}
    for fn in copy.deepcopy(functions):
        name = fn["name"]
        safe = re.sub(r"\.", "_", name)
        back[safe] = name
        params = fn.get("parameters") or {"type": "dict", "properties": {}}
        params["type"] = "object"
        params["properties"] = _cast(params.get("properties", {}))
        tools.append({"type": "function", "function": {"name": safe, "description": fn.get("description", ""), "parameters": params}})
    return tools, back


def _content_id(name: str, args_json: str, seen: dict[str, int]) -> str:
    """Identifier derived from the call itself (name and canonical arguments), so that two
    histories that differ only in order present each call under the same identifier."""
    try:
        canonical = json.dumps(json.loads(args_json), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    except (json.JSONDecodeError, TypeError):
        canonical = str(args_json)
    base = "call_" + hashlib.sha256(f"{name}|{canonical}".encode("utf-8")).hexdigest()[:12]
    seen[base] = seen.get(base, 0) + 1
    return base if seen[base] == 1 else f"{base}_{seen[base]}"


def convert_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Our histories -> OpenAI messages. Every call gets an identifier derived from its content;
    tool results are linked through the original identifier when present, otherwise to the
    earliest call that has no result yet."""
    out = []
    pending: list[str] = []
    id_map: dict[str, str] = {}
    seen: dict[str, int] = {}
    for m in messages:
        if m.get("tool_calls"):
            calls = []
            for c in m["tool_calls"]:
                fn = c["function"]
                args = fn["arguments"] if isinstance(fn["arguments"], str) else json.dumps(fn["arguments"], ensure_ascii=False)
                name = re.sub(r"\.", "_", fn["name"])
                cid = _content_id(name, args, seen)
                if c.get("id"):
                    id_map[str(c["id"])] = cid
                pending.append(cid)
                calls.append({"id": cid, "type": "function", "function": {"name": name, "arguments": args}})
            out.append({"role": "assistant", "content": None, "tool_calls": calls})
        elif m["role"] == "tool":
            original = m.get("tool_call_id")
            cid = id_map.get(str(original)) if original is not None else None
            if cid is None:
                cid = pending[0] if pending else "call_unmatched"
            if cid in pending:
                pending.remove(cid)
            out.append({"role": "tool", "tool_call_id": cid, "content": str(m.get("content", ""))})
        else:
            out.append({"role": m["role"], "content": str(m.get("content", ""))})
    return out


CACHE_MARK = {"type": "ephemeral"}


def add_cache_breakpoints(body: dict[str, Any], *, moving: bool) -> dict[str, Any]:
    """Anthropic prompt caching, which does not change the request that the model sees. Breakpoints:
    after the tool definitions (shared by every task with the same tools), at the last user message
    (shared by the sides of a pair and the branches of a turn, which first differ after it) and, when
    `moving`, at the end of the prompt (read back by the next step of the same trajectory)."""
    b = copy.deepcopy(body)
    if b.get("tools"):
        b["tools"][-1]["cache_control"] = dict(CACHE_MARK)
    for m in reversed(b["messages"]):
        if m["role"] == "user":
            m["content"] = [{"type": "text", "text": m["content"], "cache_control": dict(CACHE_MARK)}]
            break
    if moving:
        b["cache_control"] = dict(CACHE_MARK)
    return b


def shared_prefix_key(item: tuple[list[dict[str, Any]], list[dict[str, Any]]]) -> str:
    """Tools plus history up to and including the last user message."""
    messages, functions = item
    last_user = max((i for i, m in enumerate(messages) if m.get("role") == "user"), default=-1)
    blob = json.dumps([functions, messages[:last_user + 1]], sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class APIGenerator:
    def __init__(self, spec: dict[str, Any], *, log_path: Path, label: str) -> None:
        self.model_id = spec["model_id"]
        self.key = os.environ["OPENROUTER_API_KEY"]
        self.max_tokens = int(spec.get("max_tokens", 512))
        self.temperature = float(spec.get("temperature", 0.0))
        self.reasoning = spec.get("reasoning")
        self.concurrency = int(spec.get("concurrency", 8))
        self.prompt_cache = spec.get("prompt_cache")  # "anthropic" adds cache breakpoints
        # single-request units never reuse the end of their prompt, so they skip the moving breakpoint
        self.moving_breakpoint = not label.startswith("three_call_orders")
        self.timeout = float(spec.get("timeout_s", 180))
        self.max_attempts = int(spec.get("max_attempts", 6))
        self.provider = spec.get("provider_routing")
        self.log_path = log_path
        self.label = label
        self.lock = threading.Lock()
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.reasoning_tokens = 0
        self.cache_read_tokens = 0
        self.cache_write_tokens = 0
        self.requests = 0
        self.errors = 0
        self.cached = 0
        log_path.parent.mkdir(parents=True, exist_ok=True)
        # Responses are kept on disk. The k-th occurrence of an identical request in a run maps to the k-th
        # cached response, so an interrupted run resumes without repeating requests, while replicate requests
        # (the rerun control) still receive their own, independently obtained responses.
        safe = re.sub(r"[^A-Za-z0-9._-]", "_", self.model_id)
        self.cache_dir = log_path.parent / "api_cache" / safe
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.occurrence: dict[str, int] = {}

    def _post(self, body: dict[str, Any]) -> dict[str, Any]:
        data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(OPENROUTER_URL, data=data, method="POST", headers={
            "Authorization": f"Bearer {self.key}", "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _one(self, item: tuple[list[dict[str, Any]], list[dict[str, Any]]]) -> dict[str, Any]:
        messages, functions = item
        tools, back = convert_tools(functions)
        body: dict[str, Any] = {"model": self.model_id, "messages": convert_messages(messages), "tools": tools,
                                "tool_choice": "auto", "temperature": self.temperature, "max_tokens": self.max_tokens}
        if self.reasoning is not None:
            body["reasoning"] = self.reasoning
        if self.provider:
            body["provider"] = self.provider
        body_hash = hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
        with self.lock:
            k = self.occurrence.get(body_hash, 0)
            self.occurrence[body_hash] = k + 1
        cache_file = self.cache_dir / f"{body_hash}_{k}.json"
        last_error = None
        for attempt in range(self.max_attempts):
            t0 = time.time()
            try:
                from_cache = cache_file.exists()
                if from_cache:
                    resp = json.loads(cache_file.read_text(encoding="utf-8"))
                else:
                    resp = self._post(add_cache_breakpoints(body, moving=self.moving_breakpoint) if self.prompt_cache == "anthropic" else body)
                    if "error" in resp:
                        raise RuntimeError(json.dumps(resp["error"])[:300])
                    tmp = cache_file.with_suffix(".tmp")
                    tmp.write_text(json.dumps(resp, ensure_ascii=False), encoding="utf-8")
                    tmp.replace(cache_file)
                choice = resp["choices"][0]
                msg = choice.get("message") or {}
                calls = msg.get("tool_calls") or []
                if calls:
                    parsed = []
                    for c in calls:
                        fn = c.get("function") or {}
                        try:
                            args = json.loads(fn.get("arguments") or "{}")
                        except json.JSONDecodeError:
                            args = {"__unparsed_arguments__": fn.get("arguments")}
                        parsed.append({"name": back.get(fn.get("name", ""), fn.get("name", "")), "arguments": args if isinstance(args, dict) else {"__value__": args}})
                    text = json.dumps(parsed, ensure_ascii=False)
                else:
                    text = msg.get("content") or ""
                usage = resp.get("usage") or {}
                details = usage.get("completion_tokens_details") or {}
                with self.lock:
                    self.requests += 1
                    if from_cache:
                        self.cached += 1
                    self.prompt_tokens += int(usage.get("prompt_tokens") or 0)
                    self.completion_tokens += int(usage.get("completion_tokens") or 0)
                    self.reasoning_tokens += int(details.get("reasoning_tokens") or 0)
                    if not from_cache:
                        pdet = usage.get("prompt_tokens_details") or {}
                        self.cache_read_tokens += int(pdet.get("cached_tokens") or 0)
                        self.cache_write_tokens += int(pdet.get("cache_write_tokens") or 0)
                    with open(self.log_path, "a", encoding="utf-8") as fh:
                        fh.write(json.dumps({"cached": from_cache, "model": resp.get("model"), "provider": resp.get("provider"),
                                             "finish": choice.get("finish_reason"), "n_calls": len(calls), "usage": usage,
                                             "latency_s": round(time.time() - t0, 2)}) + "\n")
                return {"text": text, "finish_reason": choice.get("finish_reason"), "api_model": resp.get("model"),
                        "api_provider": resp.get("provider"),
                        "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens")}
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="ignore")[:300]
                last_error = f"HTTP {exc.code}: {detail}"
                if exc.code not in (408, 409, 429, 500, 502, 503, 504, 529):
                    break
            except Exception as exc:  # noqa: BLE001 - network errors, malformed responses
                last_error = repr(exc)[:300]
            time.sleep(min(60.0, 2.0 * (2 ** attempt)))
        with self.lock:
            self.errors += 1
            with open(self.log_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps({"error": last_error}) + "\n")
        return {"text": f"API_ERROR: {last_error}", "api_error": True}

    def generate(self, items: list[tuple[list[dict[str, Any]], list[dict[str, Any]]]]) -> list[dict[str, Any]]:
        # A cached prefix becomes readable only once its first request has been answered, so requests that
        # share a prefix (the sides of a pair, the branches of a turn) go after the first of their group.
        # The first follower of each group also goes ahead of the rest: when a leader was answered from the local
        # response cache, nothing was sent, so the provider cache is still cold.
        leaders, second, rest, count = [], [], [], {}
        for i, item in enumerate(items):
            key = shared_prefix_key(item)
            count[key] = count.get(key, 0) + 1
            (leaders if count[key] == 1 else second if count[key] == 2 else rest).append(i)
        outs: list[Any] = [None] * len(items)
        read0, prompt0 = self.cache_read_tokens, self.prompt_tokens
        with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
            for group in (leaders, second, rest):
                for i, out in zip(group, pool.map(self._one, [items[j] for j in group])):
                    outs[i] = out
        share = (self.cache_read_tokens - read0) / max(1, self.prompt_tokens - prompt0)
        print(f"{self.label}: {len(items)} requests; errors {self.errors}; prompt tokens read from provider cache {share:.0%}", flush=True)
        return outs
