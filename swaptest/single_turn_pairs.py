"""Certify single-turn pairs from the BFCL v3 categories parallel and parallel_multiple.

A pair is certified when neither call uses the other call's output and both calls are read-only
according to their function documentation. A call with an unclassifiable effect disqualifies the pair.

    python -m swaptest.single_turn_pairs --output data/single_turn_pairs.json
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from .common import canonical_json, read_json, read_jsonl, resolve, sha256_file, write_json


MUTATING_TERMS = {
    "add",
    "book",
    "buy",
    "cancel",
    "create",
    "delete",
    "deposit",
    "edit",
    "insert",
    "launch",
    "modify",
    "order",
    "paint",
    "pay",
    "play",
    "post",
    "purchase",
    "remove",
    "reserve",
    "save",
    "schedule",
    "send",
    "set",
    "start",
    "stop",
    "store",
    "submit",
    "train",
    "transfer",
    "turn",
    "update",
    "upload",
    "write",
}

READ_ONLY_TERMS = {
    "analyze",
    "area",
    "calculate",
    "check",
    "classify",
    "compare",
    "compute",
    "convert",
    "count",
    "derive",
    "detect",
    "distance",
    "estimate",
    "evaluate",
    "extract",
    "factorial",
    "fetch",
    "find",
    "gcd",
    "get",
    "hcf",
    "hypot",
    "identify",
    "inspect",
    "integral",
    "integrate",
    "lcm",
    "list",
    "lookup",
    "predict",
    "query",
    "rank",
    "read",
    "recommend",
    "retrieve",
    "search",
    "solve",
    "sum",
    "translate",
    "validate",
    "verify",
    "weather",
}

REFERENCE_RE = re.compile(
    r"(?:^|[\s_${{])(?:result|output|return(?:ed)?|previous|prior|above)(?:$|[\s_.}\]])",
    re.IGNORECASE,
)

WORD_RE = re.compile(r"[a-z][a-z0-9]*", re.IGNORECASE)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _tokens(text: str) -> set[str]:
    return {token.lower() for token in WORD_RE.findall(text)}


def classify_read_only(function: dict[str, Any]) -> tuple[bool, str]:
    name = str(function.get("name", ""))
    description = str(function.get("description", ""))
    name_tokens = _tokens(name.replace(".", " ").replace("_", " "))
    description_tokens = _tokens(description)

    denied = sorted((name_tokens | description_tokens) & MUTATING_TERMS)
    if denied:
        return False, f"mutation-term:{denied[0]}"

    allowed = sorted(name_tokens & READ_ONLY_TERMS)
    if allowed:
        return True, f"read-term:{allowed[0]}"

    return False, "unknown-read-write"


def _scalar_strings(value: Any) -> Iterable[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for child in value.values():
            yield from _scalar_strings(child)
    elif isinstance(value, list):
        for child in value:
            yield from _scalar_strings(child)


def has_result_reference(call: dict[str, Any]) -> tuple[bool, str | None]:
    for value in _scalar_strings(call.get("arguments", {})):
        if REFERENCE_RE.search(value):
            return True, value
    return False, None


def concretize_call(
    ground_truth_item: dict[str, Any],
    function_by_name: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    if len(ground_truth_item) != 1:
        raise ValueError(f"Expected one function per ground-truth item: {ground_truth_item!r}")
    name, encoded_arguments = next(iter(ground_truth_item.items()))
    if name not in function_by_name:
        raise ValueError(f"Ground-truth function {name!r} is absent from function docs")

    function = function_by_name[name]
    required = set(function.get("parameters", {}).get("required", []))
    properties = function.get("parameters", {}).get("properties", {})
    arguments: dict[str, Any] = {}
    for key, acceptable_values in encoded_arguments.items():
        if not isinstance(acceptable_values, list) or not acceptable_values:
            raise ValueError(
                f"Ground-truth parameter {name}.{key} has no acceptable value"
            )
        if key not in properties:
            if key not in required and "" in acceptable_values:
                continue
            raise ValueError(f"Ground-truth parameter {name}.{key} is undocumented")
        if key not in required and acceptable_values[0] == "":
            continue
        concrete = next(
            (value for value in acceptable_values if value != ""), None
        )
        if concrete is None:
            raise ValueError(
                f"Required ground-truth parameter {name}.{key} has no value"
            )
        arguments[key] = concrete
    return {"name": name, "arguments": arguments}


def _function_for_call(
    call: dict[str, Any], function_by_name: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    return function_by_name[call["name"]]


def _stems(text: str) -> set[str]:
    stems = set()
    for token in _tokens(text):
        if len(token) < 4:
            continue
        if token.endswith("ies") and len(token) > 5:
            token = token[:-3] + "y"
        elif token.endswith("s") and len(token) > 4:
            token = token[:-1]
        stems.add(token)
    return stems


def _empty_or_default(value: Any, schema: dict[str, Any]) -> bool:
    if value in (None, "") or value == [] or value == {}:
        return True
    return "default" in schema and value == schema["default"]


def implicit_dataflow(
    upstream_function: dict[str, Any],
    downstream_call: dict[str, Any],
    downstream_function: dict[str, Any],
) -> tuple[bool, str | None]:
    if upstream_function.get("name") == downstream_function.get("name"):
        return False, None
    upstream_terms = _stems(
        f"{upstream_function.get('name', '')} "
        f"{upstream_function.get('description', '')}"
    )
    parameters = downstream_function.get("parameters", {})
    required = set(parameters.get("required", []))
    for name, schema in parameters.get("properties", {}).items():
        if name in required or name.startswith("get_"):
            continue
        value = downstream_call.get("arguments", {}).get(name)
        overlap = sorted(upstream_terms & _stems(name))
        if overlap and _empty_or_default(value, schema):
            return True, f"implicit-default-reference:{name}:{overlap[0]}"
    return False, None


def certify_pair(
    call_u: dict[str, Any],
    call_v: dict[str, Any],
    function_by_name: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    u_read, u_reason = classify_read_only(_function_for_call(call_u, function_by_name))
    v_read, v_reason = classify_read_only(_function_for_call(call_v, function_by_name))
    u_ref, u_ref_value = has_result_reference(call_u)
    v_ref, v_ref_value = has_result_reference(call_v)
    u_function = _function_for_call(call_u, function_by_name)
    v_function = _function_for_call(call_v, function_by_name)
    implicit_uv, implicit_uv_reason = implicit_dataflow(
        u_function, call_v, v_function
    )
    implicit_vu, implicit_vu_reason = implicit_dataflow(
        v_function, call_u, u_function
    )
    no_dataflow = not (
        u_ref or v_ref or implicit_uv or implicit_vu
    )
    no_write_conflict = u_read and v_read
    certified = no_dataflow and no_write_conflict
    return {
        "certified": certified,
        "no_dataflow": no_dataflow,
        "no_write_conflict": no_write_conflict,
        "u_read_only": u_read,
        "v_read_only": v_read,
        "u_reason": u_reason,
        "v_reason": v_reason,
        "reference_value": u_ref_value or v_ref_value,
        "implicit_dataflow_reason": implicit_uv_reason or implicit_vu_reason,
        "policy": "read-only-only",
    }


def deterministic_mock(task_id: str, call: dict[str, Any]) -> dict[str, Any]:
    digest = sha256_bytes(f"{task_id}\0{canonical_json(call)}".encode("utf-8"))
    return {"ok": True, "mock_id": digest[:24]}


def build_pairs(
    prompts: list[dict[str, Any]],
    answers: list[dict[str, Any]],
    category: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if [x["id"] for x in prompts] != [x["id"] for x in answers]:
        raise ValueError(f"Prompt/answer IDs do not align for {category}")

    certified: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for prompt, answer in zip(prompts, answers, strict=True):
        functions = prompt["function"]
        function_by_name = {function["name"]: function for function in functions}
        calls = [
            concretize_call(item, function_by_name)
            for item in answer["ground_truth"]
        ]
        user_messages = prompt["question"][0]
        if len(user_messages) != 1 or user_messages[0].get("role") != "user":
            raise ValueError(f"Unexpected BFCL question structure for {prompt['id']}")
        user_request = user_messages[0]["content"]

        for u_index, v_index in itertools.combinations(range(len(calls)), 2):
            call_u, call_v = calls[u_index], calls[v_index]
            certificate = certify_pair(call_u, call_v, function_by_name)
            record = {
                "pair_id": f"{prompt['id']}__{u_index}_{v_index}",
                "task_id": prompt["id"],
                "category": category,
                "user_request": user_request,
                "functions": functions,
                "call_u": call_u,
                "call_v": call_v,
                "result_u": deterministic_mock(prompt["id"], call_u),
                "result_v": deterministic_mock(prompt["id"], call_v),
                "certificate": certificate,
            }
            (certified if certificate["certified"] else rejected).append(record)
    return certified, rejected


def certify_all(config: dict[str, Any]) -> list[dict[str, Any]]:
    certified: list[dict[str, Any]] = []
    root = resolve(config["bfcl"]["data_root"])
    for category, spec in config["bfcl"]["categories"].items():
        for kind in ("prompt", "answer"):
            if sha256_file(root / spec[f"{kind}_file"]) != spec[f"{kind}_sha256"]:
                raise ValueError(f"Benchmark file differs from BFCL v1.3: {spec[f'{kind}_file']}")
        pairs, _rejected = build_pairs(read_jsonl(root / spec["prompt_file"]), read_jsonl(root / spec["answer_file"]), category)
        certified.extend(pairs)
    return sorted(certified, key=lambda row: row["pair_id"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("configs/single_turn.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    pairs = certify_all(read_json(args.config))
    write_json(args.output, pairs)
    print(f"{len(pairs)} pairs over {len({p['task_id'] for p in pairs})} tasks", dict(Counter(p["category"] for p in pairs)))


if __name__ == "__main__":
    main()
