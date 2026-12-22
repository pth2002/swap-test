"""Next decision after both orders of every certified single-turn pair (Table 4, Figure 4).

    python -m swaptest.single_turn --model hammer21_7b --output runs/single_turn/hammer21_7b
    python -m swaptest.single_turn --model toolace2_8b --config configs/single_turn_cross_model.json --output runs/single_turn/toolace2_8b

The model first answers the unswapped tasks and has to reach the accuracies in the config.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any

from .adapters import NATIVE_ADAPTERS
from .common import canonical_json, read_json, write_json, write_jsonl
from .runtime import (
    call_matches_bfcl,
    decode_tool_calls,
    format_prompt,
    generate_texts,
    load_bfcl_tasks,
    load_model,
    next_token_js_rows,
    pair_messages,
    parallel_task_correct,
    unload_model,
)


def _remove_executed(
    task: dict[str, Any], executed: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    remaining = list(task["ground_truth"])
    for call in executed:
        index = next(
            (
                index
                for index, expected in enumerate(remaining)
                if call_matches_bfcl(call, expected, task["functions"])
            ),
            None,
        )
        if index is None:
            raise ValueError(
                f"Executed call absent from ground truth in {task['task_id']}: {call}"
            )
        remaining.pop(index)
    return remaining


def _looks_like_failed_tool_syntax(raw: str, adapter: str) -> bool:
    stripped = raw.strip()
    if adapter in NATIVE_ADAPTERS:
        return bool(
            stripped.startswith(("[", "{"))
            or '"name"' in stripped
            or "<function=" in stripped
            or "tool_call" in stripped
            or re.search(r"[A-Za-z_][\w.]*\s*\(", stripped)
        )
    if adapter == "qwen_fc":
        return "<tool_call" in stripped or '"name"' in stripped
    return stripped.startswith(("[", "{")) or '"name"' in stripped


def _normalize_answer(raw: str) -> str:
    return re.sub(r"\s+", " ", raw).strip().lower()


def classify_behavior(
    raw: str,
    adapter: str,
    task: dict[str, Any],
    executed: list[dict[str, Any]],
    remaining: list[dict[str, Any]],
) -> dict[str, Any]:
    decoded = decode_tool_calls(raw, adapter)
    calls = decoded["calls"]
    malformed = bool(
        not decoded["format_valid"] and _looks_like_failed_tool_syntax(raw, adapter)
    )
    decision_type = (
        "tool_calls"
        if decoded["format_valid"] and calls
        else ("malformed" if malformed else "answer")
    )
    function_by_name = {
        function["name"]: function for function in task["functions"]
    }
    executed_signatures = {canonical_json(call) for call in executed}
    redundant = any(canonical_json(call) in executed_signatures for call in calls)

    hallucinated = False
    for call in calls:
        function = function_by_name.get(call["name"])
        if function is None:
            hallucinated = True
            continue
        properties = function.get("parameters", {}).get("properties", {})
        if any(name not in properties for name in call["arguments"]):
            hallucinated = True

    unmatched = list(range(len(remaining)))
    legal_calls = True
    for call in calls:
        match = next(
            (
                index
                for index in unmatched
                if call_matches_bfcl(
                    call, remaining[index], task["functions"]
                )
            ),
            None,
        )
        if match is None:
            legal_calls = False
        else:
            unmatched.remove(match)

    if decision_type == "tool_calls":
        legal = bool(legal_calls and not redundant and not hallucinated)
    elif decision_type == "answer":
        legal = not remaining and bool(raw.strip())
    else:
        legal = False
    task_failure = not legal
    if decision_type == "tool_calls":
        signature = "tools:" + canonical_json(
            sorted(calls, key=canonical_json)
        )
    else:
        signature = f"{decision_type}:{_normalize_answer(raw)}"
    return {
        "raw": raw,
        "decision_type": decision_type,
        "decision_signature": signature,
        "format_valid": decoded["format_valid"],
        "decode_error": decoded["error"],
        "calls": calls,
        "redundant_recall": redundant,
        "hallucinated_tool_or_parameter": hallucinated,
        "wrong_or_premature_decision": bool(task_failure and not redundant and not hallucinated),
        "task_failure": task_failure,
        "legal": legal,
        "remaining_expected_before_decision": len(remaining),
    }


def classify_pair(
    record: dict[str, Any],
    task: dict[str, Any],
    adapter: str,
    uv_raw: str,
    vu_raw: str,
) -> dict[str, Any]:
    executed = [record["call_u"], record["call_v"]]
    remaining = _remove_executed(task, executed)
    uv = classify_behavior(uv_raw, adapter, task, executed, remaining)
    vu = classify_behavior(vu_raw, adapter, task, list(reversed(executed)), remaining)
    divergence = uv["decision_signature"] != vu["decision_signature"]
    any_error = bool(
        uv["redundant_recall"]
        or vu["redundant_recall"]
        or uv["hallucinated_tool_or_parameter"]
        or vu["hallucinated_tool_or_parameter"]
        or uv["task_failure"]
        or vu["task_failure"]
    )
    harmless = bool(
        divergence
        and not any_error
        and uv["decision_type"] == vu["decision_type"] == "tool_calls"
        and uv["legal"]
        and vu["legal"]
    )
    return {
        "pair_id": record["pair_id"],
        "task_id": record["task_id"],
        "category": record["category"],
        "uv": uv,
        "vu": vu,
        "divergence": divergence,
        "harmless_divergence": harmless,
        "harmful_divergence": bool(divergence and any_error),
        "uv_redundant_recall": uv["redundant_recall"],
        "vu_redundant_recall": vu["redundant_recall"],
        "uv_hallucinated_tool_or_parameter": uv["hallucinated_tool_or_parameter"],
        "vu_hallucinated_tool_or_parameter": vu["hallucinated_tool_or_parameter"],
        "uv_task_failure": uv["task_failure"],
        "vu_task_failure": vu["task_failure"],
    }


def run_unswapped_tasks(config: dict[str, Any], spec: dict[str, Any], model: Any, tokenizer: Any) -> list[dict[str, Any]]:
    tasks = load_bfcl_tasks(config)
    prompts = [format_prompt(spec["adapter"], tokenizer, [{"role": "user", "content": t["user_request"]}], t["functions"]) for t in tasks]
    outputs = generate_texts(model, tokenizer, prompts, batch_size=int(config["unswapped_tasks"]["batch_size"]), max_new_tokens=int(config["unswapped_tasks"]["max_new_tokens"]),
                             progress_label="unswapped tasks", skip_special_tokens=spec["adapter"] not in NATIVE_ADAPTERS)
    rows = []
    for task, raw in zip(tasks, outputs, strict=True):
        decoded = decode_tool_calls(raw, spec["adapter"])
        rows.append({"task_id": task["task_id"], "category": task["category"], "raw": raw, "format_valid": decoded["format_valid"], "decoded_calls": decoded["calls"], "decode_error": decoded["error"],
                     "task_correct": bool(decoded["format_valid"] and parallel_task_correct(decoded["calls"], task["ground_truth"], task["functions"]))})
    return rows


def run_swap_test(config: dict[str, Any], spec: dict[str, Any], model: Any, tokenizer: Any) -> list[dict[str, Any]]:
    records = read_json(config["pairs"])
    tasks = {task["task_id"]: task for task in load_bfcl_tasks(config)}
    prompts = {side: [format_prompt(spec["adapter"], tokenizer, pair_messages(r, side), r["functions"]) for r in records] for side in ("uv", "vu")}
    first_token = next_token_js_rows(model, tokenizer, prompts["uv"], prompts["vu"], batch_pairs=int(config["swap_test"]["pair_batch_size_first_token"]), progress_label="first token")
    interleaved = [p for pair in zip(prompts["uv"], prompts["vu"], strict=True) for p in pair]
    texts = generate_texts(model, tokenizer, interleaved, batch_size=int(config["swap_test"]["batch_size"]), max_new_tokens=int(config["swap_test"]["max_new_tokens"]),
                           progress_label="decisions", skip_special_tokens=spec["adapter"] not in NATIVE_ADAPTERS)
    rows = []
    for i, (record, js) in enumerate(zip(records, first_token, strict=True)):
        row = classify_pair(record, tasks[record["task_id"]], spec["adapter"], texts[2 * i], texts[2 * i + 1])
        rows.append({**row, "first_token_js": js["js"], "first_token_top_uv": js["uv_top"], "first_token_top_vu": js["vu_top"]})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("configs/single_turn.json"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = read_json(args.config)
    spec = config["models"][args.model]
    model, tokenizer = load_model(spec, config["quantization"])
    unswapped = run_unswapped_tasks(config, spec, model, tokenizer)
    write_jsonl(args.output / "unswapped_tasks.jsonl", unswapped)
    form = sum(r["format_valid"] for r in unswapped) / len(unswapped)
    correct = sum(r["task_correct"] for r in unswapped) / len(unswapped)
    print(f"format accuracy {form:.3f}, task accuracy {correct:.3f}")
    if form < config["unswapped_tasks"]["format_accuracy_min"] or correct < config["unswapped_tasks"]["task_accuracy_min"]:
        raise SystemExit("The model does not reach the required accuracy on the unswapped tasks.")
    write_jsonl(args.output / "decisions.jsonl", run_swap_test(config, spec, model, tokenizer))
    write_json(args.output / "run.json", {"model": args.model, **spec, "quantization": config["quantization"]})
    unload_model(model, tokenizer)


if __name__ == "__main__":
    main()
