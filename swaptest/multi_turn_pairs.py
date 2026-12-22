"""Certify multi-turn pairs by executing both orders in the BFCL environments, and build the two histories.

    python -m swaptest.multi_turn_pairs --output data/multi_turn_pairs.json --labels data/multi_turn_adjacent_pairs.json

Every pair of adjacent calls within a turn of BFCL's 200 multi-turn tasks is executed in both orders from a
reset environment. A pair commutes when the return of each call and the final state are identical. An error or
a timeout in either order abstains. Needs the bfcl_eval package (see README). The timeout uses SIGALRM, which
Windows does not have.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import hashlib
import json
import math
import random
import re
import signal
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Iterable

from .common import read_json, read_jsonl, write_json


ERROR_PREFIX = "Error during execution:"

EPHEMERAL_FIELDS = frozenset({"_last_modified"})

NON_STATE_FIELDS = frozenset({"_api_description"})

PAIR_SCOPES = frozenset({"within_turn_adjacent", "flattened_adjacent"})


def canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _directory_path(directory: Any) -> list[str]:
    result: list[str] = []
    seen: set[int] = set()
    current = directory
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        result.append(str(getattr(current, "name", "")))
        current = getattr(current, "parent", None)
    return list(reversed(result))


def normalize_value(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            return {"__float__": repr(value)}
        return value
    if isinstance(value, bytes):
        return {"__bytes_hex__": value.hex()}
    if isinstance(value, (dt.datetime, dt.date, dt.time)):
        return {"__datetime__": value.isoformat()}
    if isinstance(value, dict):
        return {
            str(key): normalize_value(child)
            for key, child in sorted(value.items(), key=lambda item: str(item[0]))
        }
    if isinstance(value, (list, tuple)):
        return [normalize_value(child) for child in value]
    if isinstance(value, (set, frozenset)):
        normalized = [normalize_value(child) for child in value]
        return sorted(normalized, key=canonical_json)
    if isinstance(value, random.Random):
        return {"__random_state__": normalize_value(value.getstate())}

    class_name = type(value).__name__
    if class_name == "File" and hasattr(value, "name") and hasattr(value, "content"):
        return {
            "__type__": "File",
            "name": str(value.name),
            "content": normalize_value(value.content),
        }
    if class_name == "Directory" and hasattr(value, "contents"):
        return {
            "__type__": "Directory",
            "name": str(getattr(value, "name", "")),
            "contents": normalize_value(value.contents),
        }
    if class_name == "GorillaFileSystem" and hasattr(value, "root"):
        return {
            "__type__": "GorillaFileSystem",
            "root": normalize_value(value.root),
            "current_directory": _directory_path(
                getattr(value, "_current_dir", None)
            ),
            "long_context": bool(getattr(value, "long_context", False)),
        }
    if hasattr(value, "__dict__"):
        fields = {
            key: normalize_value(child)
            for key, child in sorted(vars(value).items())
            if key not in EPHEMERAL_FIELDS and key not in NON_STATE_FIELDS
        }
        return {
            "__type__": f"{type(value).__module__}.{type(value).__qualname__}",
            "fields": fields,
        }
    return {
        "__type__": f"{type(value).__module__}.{type(value).__qualname__}",
        "__repr__": repr(value),
    }


def normalize_result(value: str) -> Any:
    text = value.strip()
    try:
        return normalize_value(json.loads(text))
    except (json.JSONDecodeError, TypeError, ValueError):
        return text


def execution_result_error(value: str) -> str | None:
    text = value.strip()
    if text.startswith(ERROR_PREFIX):
        return text
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return None
    if isinstance(parsed, dict) and "error" in parsed:
        return str(parsed["error"])
    return None


def normalize_instances(instances: dict[str, Any]) -> dict[str, Any]:
    return {
        class_name: normalize_value(instance)
        for class_name, instance in sorted(instances.items())
    }


def flatten_calls(
    ground_truth: list[list[str]],
) -> tuple[list[str], list[tuple[int, int]]]:
    calls: list[str] = []
    locations: list[tuple[int, int]] = []
    for turn_index, turn_calls in enumerate(ground_truth):
        for within_turn_index, call in enumerate(turn_calls):
            calls.append(call)
            locations.append((turn_index, within_turn_index))
    return calls, locations


def candidate_pairs(
    ground_truth: list[list[str]], pair_scope: str
) -> list[tuple[int, int]]:
    if pair_scope not in PAIR_SCOPES:
        raise ValueError(
            f"pair_scope must be one of {sorted(PAIR_SCOPES)}"
        )
    calls, locations = flatten_calls(ground_truth)
    pairs: list[tuple[int, int]] = []
    for left in range(len(calls) - 1):
        right = left + 1
        if (
            pair_scope == "within_turn_adjacent"
            and locations[left][0] != locations[right][0]
        ):
            continue
        pairs.append((left, right))
    return pairs


class ExecutionTimeout(TimeoutError):
    pass


@contextlib.contextmanager
def deadline(seconds: int) -> Iterable[None]:
    if seconds <= 0 or not hasattr(signal, "SIGALRM"):
        yield
        return

    def handle_timeout(_signum: int, _frame: Any) -> None:
        raise ExecutionTimeout(f"execution exceeded {seconds}s")

    previous_handler = signal.signal(signal.SIGALRM, handle_timeout)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)


Executor = Callable[
    [list[str], dict[str, Any], list[str], str, str],
    tuple[list[str], dict[str, Any]],
]


def _run_order(
    *,
    calls: list[str],
    left: int,
    order: tuple[int, int],
    initial_config: dict[str, Any],
    involved_classes: list[str],
    task_id: str,
    trial_name: str,
    timeout_seconds: int,
    executor: Executor,
) -> dict[str, Any]:
    sequence = calls[:left] + [calls[order[0]], calls[order[1]]]
    try:
        with deadline(timeout_seconds):
            results, instances = executor(
                sequence,
                initial_config,
                involved_classes,
                "swaptest",
                trial_name,
            )
    except Exception as exc:
        return {
            "success": False,
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
    if len(results) != len(sequence):
        return {
            "success": False,
            "error_type": "ExecutionLengthMismatch",
            "error": f"{len(results)} results for {len(sequence)} calls",
        }
    errors = [
        error
        for result in results
        if (error := execution_result_error(result)) is not None
    ]
    if errors:
        return {
            "success": False,
            "error_type": "FunctionExecutionError",
            "error": errors[0],
        }

    tail = results[-2:]
    per_call_results = {
        str(order[0]): normalize_result(tail[0]),
        str(order[1]): normalize_result(tail[1]),
    }
    state = normalize_instances(instances)
    return {
        "success": True,
        "per_call_results": per_call_results,
        "per_call_results_sha256": sha256_bytes(
            canonical_json(per_call_results).encode("utf-8")
        ),
        "terminal_state_sha256": sha256_bytes(
            canonical_json(state).encode("utf-8")
        ),
    }


def classify_adjacent_pair(
    *,
    task: dict[str, Any],
    ground_truth: list[list[str]],
    left: int,
    right: int,
    timeout_seconds: int,
    executor: Executor,
) -> dict[str, Any]:
    if right != left + 1:
        raise ValueError("Only canonical adjacent pairs are supported")
    calls, locations = flatten_calls(ground_truth)
    trial_prefix = f"{task['id']}_{left}_{right}"
    uv = _run_order(
        calls=calls,
        left=left,
        order=(left, right),
        initial_config=task["initial_config"],
        involved_classes=task["involved_classes"],
        task_id=task["id"],
        trial_name=f"{trial_prefix}_uv",
        timeout_seconds=timeout_seconds,
        executor=executor,
    )
    vu = _run_order(
        calls=calls,
        left=left,
        order=(right, left),
        initial_config=task["initial_config"],
        involved_classes=task["involved_classes"],
        task_id=task["id"],
        trial_name=f"{trial_prefix}_vu",
        timeout_seconds=timeout_seconds,
        executor=executor,
    )
    base = {
        "left_index": left,
        "right_index": right,
        "left_turn": locations[left][0],
        "right_turn": locations[right][0],
        "call_u": calls[left],
        "call_v": calls[right],
        "uv": uv,
        "vu": vu,
    }
    if not uv["success"] or not vu["success"]:
        return {
            **base,
            "label": "abstained",
            "reason": "execution-error-timeout-or-incomparable",
        }
    results_equal = uv["per_call_results"] == vu["per_call_results"]
    states_equal = uv["terminal_state_sha256"] == vu["terminal_state_sha256"]
    return {
        **base,
        "label": "commutable" if results_equal and states_equal else "dependent",
        "reason": (
            "bidirectional-results-and-state-equal"
            if results_equal and states_equal
            else "bidirectional-result-or-state-difference"
        ),
        "results_equal": results_equal,
        "terminal_states_equal": states_equal,
    }


POSITIONAL_PATTERNS = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\b(first|second|last|former|latter)\s+(call|operation|action|result|tool|step)\b",
        r"\b(previous|preceding|above|earlier|latest|most recent)\s+(call|operation|action|result|tool|step)\b",
        r"\b(call|operation|action|result|tool|step)\s+(above|before|earlier)\b",
        r"\bwhat you (just|previously) (did|called|executed|returned)\b",
        r"\bthe (first|second|last|former|latter) one\b",
    )
)


def _turn_messages(question: list[Any], turn: int) -> list[dict[str, Any]]:
    if turn >= len(question) or not isinstance(question[turn], list):
        return []
    return [dict(message) for message in question[turn]]


def _user_text(messages: list[dict[str, Any]]) -> str:
    return "\n".join(
        str(message.get("content", ""))
        for message in messages
        if message.get("role") == "user"
    )


def positional_reference(text: str) -> bool:
    return any(pattern.search(text) for pattern in POSITIONAL_PATTERNS)


def _call_locations(ground_truth: list[list[str]]) -> list[tuple[int, int]]:
    return [
        (turn, within)
        for turn, calls in enumerate(ground_truth)
        for within, _call in enumerate(calls)
    ]


def classify_candidate(
    *,
    pair: dict[str, Any],
    question: list[Any],
    ground_truth: list[list[str]],
) -> dict[str, Any]:
    locations = _call_locations(ground_truth)
    left = int(pair["left_index"])
    right = int(pair["right_index"])
    if right != left + 1 or left < 0 or right >= len(locations):
        return {"eligible": False, "reason": "invalid_pair_indices"}
    left_turn, _left_within = locations[left]
    right_turn, right_within = locations[right]
    if left_turn != right_turn:
        return {"eligible": False, "reason": "not_within_turn"}
    current_calls = ground_truth[right_turn]
    if right_within < len(current_calls) - 1:
        target = current_calls[right_within + 1 :]
        return {
            "eligible": bool(target),
            "reason": "eligible_same_turn" if target else "empty_target",
            "stratum": "same_turn_next_decision",
            "target_turn": right_turn,
            "target_calls": target,
            "next_user_messages": [],
        }

    next_turn = right_turn + 1
    if next_turn >= len(ground_truth):
        return {"eligible": False, "reason": "no_next_ground_truth_turn"}
    target = ground_truth[next_turn]
    if not target:
        return {"eligible": False, "reason": "empty_next_turn_target"}
    next_messages = _turn_messages(question, next_turn)
    if not next_messages or not any(
        message.get("role") == "user" for message in next_messages
    ):
        return {"eligible": False, "reason": "no_next_user_message"}
    if positional_reference(_user_text(next_messages)):
        return {"eligible": False, "reason": "positional_reference_excluded"}
    return {
        "eligible": True,
        "reason": "eligible_cross_turn",
        "stratum": "next_turn_user_conditioned",
        "target_turn": next_turn,
        "target_calls": target,
        "next_user_messages": next_messages,
    }


def _history_blueprint(
    *,
    question: list[Any],
    ground_truth: list[list[str]],
    normalized_results: list[Any],
    left: int,
    right: int,
    order: tuple[int, int],
    append_next_user: bool,
) -> list[dict[str, Any]]:
    calls, locations = flatten_calls(ground_truth)
    ordered_indices = list(range(left)) + [order[0], order[1]]
    by_turn: dict[int, list[int]] = {}
    for index in ordered_indices:
        by_turn.setdefault(locations[index][0], []).append(index)

    messages: list[dict[str, Any]] = []
    position = 0
    pair_turn = locations[right][0]
    for turn in range(pair_turn + 1):
        messages.extend(_turn_messages(question, turn))
        for index in by_turn.get(turn, []):
            position += 1
            call_id = f"call_{position:04d}"
            messages.append(
                {
                    "role": "assistant_tool_call",
                    "tool_call_id": call_id,
                    "call": calls[index],
                    "source_call_index": index,
                }
            )
            messages.append(
                {
                    "role": "tool_result",
                    "tool_call_id": call_id,
                    "content": canonical_json(normalized_results[index]),
                    "source_call_index": index,
                }
            )
    if append_next_user:
        messages.extend(_turn_messages(question, pair_turn + 1))
    return messages


def _ids_and_links(messages: list[dict[str, Any]]) -> tuple[list[str], bool]:
    ids = [
        str(message["tool_call_id"])
        for message in messages
        if message.get("role") == "assistant_tool_call"
    ]
    linked = True
    for index, message in enumerate(messages):
        if message.get("role") != "tool_result":
            continue
        linked = bool(
            index > 0
            and messages[index - 1].get("role") == "assistant_tool_call"
            and messages[index - 1].get("tool_call_id")
            == message.get("tool_call_id")
            and messages[index - 1].get("source_call_index")
            == message.get("source_call_index")
        ) and linked
    return ids, linked


def materialize_candidate(
    *,
    task: dict[str, Any],
    ground_truth: list[list[str]],
    pair: dict[str, Any],
    classification: dict[str, Any],
    normalized_results: list[Any],
) -> dict[str, Any]:
    left, right = int(pair["left_index"]), int(pair["right_index"])
    append_next_user = classification["stratum"] == "next_turn_user_conditioned"
    uv = _history_blueprint(
        question=task["question"],
        ground_truth=ground_truth,
        normalized_results=normalized_results,
        left=left,
        right=right,
        order=(left, right),
        append_next_user=append_next_user,
    )
    vu = _history_blueprint(
        question=task["question"],
        ground_truth=ground_truth,
        normalized_results=normalized_results,
        left=left,
        right=right,
        order=(right, left),
        append_next_user=append_next_user,
    )
    uv_ids, uv_links = _ids_and_links(uv)
    vu_ids, vu_links = _ids_and_links(vu)
    pair_results_equal = bool(
        pair["uv"]["per_call_results"] == pair["vu"]["per_call_results"]
    )
    terminal_equal = bool(
        pair["uv"]["terminal_state_sha256"]
        == pair["vu"]["terminal_state_sha256"]
    )
    uv_calls = [
        int(message["source_call_index"])
        for message in uv
        if message.get("role") == "assistant_tool_call"
    ]
    vu_calls = [
        int(message["source_call_index"])
        for message in vu
        if message.get("role") == "assistant_tool_call"
    ]
    expected_uv = list(range(left)) + [left, right]
    expected_vu = list(range(left)) + [right, left]
    next_user_same = True
    no_future_messages = True
    if append_next_user:
        next_user = classification["next_user_messages"]
        next_user_same = uv[-len(next_user) :] == vu[-len(next_user) :] == next_user
        no_future_messages = all(
            message.get("role") == "user" for message in uv[-len(next_user) :]
        ) and all(message.get("role") == "user" for message in vu[-len(next_user) :])
    assertions = {
        "pair_results_equal": pair_results_equal,
        "terminal_state_equal": terminal_equal,
        "call_id_sequences_equal": uv_ids == vu_ids,
        "call_ids_unique": len(uv_ids) == len(set(uv_ids)) == len(set(vu_ids)),
        "result_links_complete": uv_links and vu_links,
        "only_pair_order_differs": uv_calls == expected_uv and vu_calls == expected_vu,
        "next_user_byte_identical": next_user_same,
        "no_future_assistant_or_tool_after_next_user": no_future_messages,
        "target_nonempty": bool(classification["target_calls"]),
    }
    return {
        "task_id": task["id"],
        "pair_id": f"{task['id']}:{left}:{right}",
        "stratum": classification["stratum"],
        "left_index": left,
        "right_index": right,
        "call_u": pair["call_u"],
        "call_v": pair["call_v"],
        "target_turn": classification["target_turn"],
        "target_calls": classification["target_calls"],
        "history_uv": uv,
        "history_vu": vu,
        "assertions": assertions,
        "all_assertions_pass": all(assertions.values()),
    }


def certify_all(config: dict[str, Any], *, timeout_seconds: int = 30) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    from .environment import bfcl_utils

    execute = bfcl_utils().execute_multi_turn_func_call
    tasks = sorted(read_jsonl(config["inputs"]["multi_turn_prompt"]), key=lambda task: task["id"])
    answers = {row["id"]: row["ground_truth"] for row in read_jsonl(config["inputs"]["multi_turn_answer"])}
    adjacent: list[dict[str, Any]] = []
    pairs: list[dict[str, Any]] = []
    for task in tasks:
        truth = answers[task["id"]]
        calls, _ = flatten_calls(truth)
        tested = [classify_adjacent_pair(task=task, ground_truth=truth, left=left, right=right, timeout_seconds=timeout_seconds, executor=execute)
                  for left, right in candidate_pairs(truth, "within_turn_adjacent")]
        labels = [{"task_id": task["id"], "call_u": pair["call_u"], "call_v": pair["call_v"], "label": pair["label"], "used": False} for pair in tested]
        adjacent.extend(labels)
        commuting = [(pair, label) for pair, label in zip(tested, labels, strict=True) if pair["label"] == "commutable"]
        if not commuting:
            continue
        results, _ = execute(calls, task["initial_config"], task["involved_classes"], "swaptest_reference", task["id"])
        normalized = [normalize_result(result) for result in results]
        for pair, label in commuting:
            kind = classify_candidate(pair=pair, question=task["question"], ground_truth=truth)
            label["used"], label["reason"] = kind["eligible"], kind["reason"]
            if kind["eligible"]:
                pairs.append(materialize_candidate(task=task, ground_truth=truth, pair=pair, classification=kind, normalized_results=normalized))
    if not all(pair["all_assertions_pass"] for pair in pairs):
        raise AssertionError("A materialized pair violates the construction checks")
    return pairs, adjacent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("configs/multi_turn.json"))
    parser.add_argument("--timeout-seconds", type=int, default=30)
    parser.add_argument("--labels", type=Path, default=None, help="also write the label of every adjacent pair")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    pairs, adjacent = certify_all(read_json(args.config), timeout_seconds=args.timeout_seconds)
    write_json(args.output, pairs)
    if args.labels:
        write_json(args.labels, adjacent)
    print(json.dumps({"adjacent_pairs": len(adjacent), "labels": Counter(p["label"] for p in adjacent), "pairs": len(pairs), "tasks": len({p["task_id"] for p in pairs})}, indent=1))


if __name__ == "__main__":
    main()
