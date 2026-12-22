"""Executable BFCL environments, multi-turn trajectories and scoring.

Execution and scoring follow BFCL's multi-turn rules: a turn succeeds when every public attribute of every
environment object equals the ground-truth environment and all reference responses appear among the agent's.
"""
from __future__ import annotations

import copy
import importlib
import json
import re
from typing import Any, Callable

from .calls import blueprint_to_messages, parse_call_expression
from .multi_turn_pairs import ERROR_PREFIX, canonical_json, normalize_result
from .runtime import decode_tool_calls, format_prompt


BLOCKED_FUNCTION_NAMES = {"kill", "exit", "quit", "remove", "unlink", "popen", "Popen", "run"}


def bfcl_utils() -> Any:
    """BFCL's multi-turn utilities. Install bfcl_eval from the gorilla repository at tag v1.3."""
    return importlib.import_module("bfcl_eval.eval_checker.multi_turn_eval.multi_turn_utils")


class Environment:
    """One isolated set of BFCL class instances (no module-level globals)."""

    def __init__(self, utils: Any, initial_config: dict[str, Any], involved_classes: list[str]) -> None:
        self._utils = utils
        self.instances: dict[str, Any] = {}
        self._namespace: dict[str, Any] = {}
        self._method_to_var: dict[str, str] = {}
        for class_name in involved_classes:
            module = importlib.import_module(utils.CLASS_FILE_PATH_MAPPING[class_name])
            instance = getattr(module, class_name)()
            if class_name not in utils.STATELESS_CLASSES:
                instance._load_scenario(copy.deepcopy(initial_config.get(class_name, {})), long_context=False)
            var = f"inst_{class_name.lower()}"
            self.instances[class_name] = instance
            self._namespace[var] = instance
            for name in dir(instance):
                if name.startswith("_"):
                    continue
                if callable(getattr(instance, name)):
                    self._method_to_var[name] = var

    def known_method(self, name: str) -> bool:
        return name in self._method_to_var

    def execute(self, call_strings: list[str]) -> list[str]:
        """Same semantics as BFCL execute_multi_turn_func_call, per call string."""
        results: list[str] = []
        for call in call_strings:
            try:
                head = call.split("(", 1)[0]
                if "." in head:
                    head = head.split(".")[1]
                if head in BLOCKED_FUNCTION_NAMES:
                    raise Exception(f"Function call {head} is not allowed.")
                rewritten = self._utils._process_method_calls(call, self._method_to_var)
                value = eval(rewritten, {"__builtins__": {}}, dict(self._namespace))  # noqa: S307 (BFCL semantics)
                if isinstance(value, str):
                    text = value
                elif isinstance(value, dict):
                    try:
                        text = json.dumps(value)
                    except Exception:
                        text = str(value)
                else:
                    text = str(value)
                results.append(text)
            except Exception as exc:  # noqa: BLE001 - mirrors BFCL
                results.append(f"{ERROR_PREFIX} {exc}")
        return results

    def state(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for class_name, instance in sorted(self.instances.items()):
            out[class_name] = {k: v for k, v in vars(instance).items() if not k.startswith("_")}
        return out


def compare_states(model_env: Environment, truth_env: Environment) -> dict[str, Any]:
    """BFCL state_checker semantics: every public attribute equal, per class."""
    differences: dict[str, Any] = {}
    for class_name, truth in truth_env.instances.items():
        model = model_env.instances[class_name]
        for attr in vars(truth):
            if attr.startswith("_"):
                continue
            if getattr(model, attr) != getattr(truth, attr):
                differences.setdefault(class_name, []).append(attr)
    return {"match": not differences, "differing_attributes": differences}


def responses_cover(truth_responses: list[str], model_responses: list[str]) -> dict[str, Any]:
    """BFCL response_checker semantics: unordered multiset containment."""
    pool = list(model_responses)
    missing: list[str] = []
    for item in truth_responses:
        try:
            pool.remove(item)
        except ValueError:
            missing.append(item)
    return {"match": not missing, "missing_count": len(missing)}


def call_to_python(call: dict[str, Any]) -> str:
    args = ", ".join(f"{key}={value!r}" for key, value in call["arguments"].items())
    return f"{call['name']}({args})"


def _classify_stop(raw: str, decoded: dict[str, Any]) -> str:
    if decoded["format_valid"]:
        return "empty_calls"
    stripped = raw.strip()
    if stripped.startswith("[") or stripped.startswith("{") or stripped.startswith("```"):
        return "malformed"
    return "answer"


class Trajectory:
    def __init__(self, *, pair: dict[str, Any], side: str, task: dict[str, Any], functions: list[dict[str, Any]], utils: Any) -> None:
        self.pair = pair
        self.side = side
        self.task = task
        self.functions = functions
        self.function_names = {str(f["name"]) for f in functions}
        history = pair[f"history_{side}"]
        self.messages: list[dict[str, Any]] = blueprint_to_messages(history, functions)
        self.env = Environment(utils, task["initial_config"], task["involved_classes"])
        executed = [str(e["call"]) for e in history if e.get("role") == "assistant_tool_call"]
        self.history_calls = executed
        self.history_responses = self.env.execute(executed)
        # sanity: the rebuilt results should equal what the history showed the model
        shown = [str(e["content"]) for e in history if e.get("role") == "tool_result"]
        rebuilt = [canonical_json(normalize_result(r)) for r in self.history_responses]
        self.history_replay_consistent = shown == rebuilt
        self.executed_signatures = {
            canonical_json(parse_call_expression(c, functions)) for c in executed
        }
        self.call_counter = len(executed)
        self.steps: list[dict[str, Any]] = []
        self.rollout_calls: list[dict[str, Any]] = []
        self.rollout_responses: list[str] = []
        self.stop_reason: str | None = None
        self.consecutive_error_steps = 0
        self.first_raw: str | None = None

    @property
    def active(self) -> bool:
        return self.stop_reason is None

    def prompt(self, adapter: str) -> str:
        return format_prompt(adapter, None, self.messages, self.functions)

    def step(self, raw: str, adapter: str, *, max_steps: int, max_consecutive_error_steps: int) -> None:
        if self.first_raw is None:
            self.first_raw = raw
        decoded = decode_tool_calls(raw, adapter)
        record: dict[str, Any] = {"raw": raw, "format_valid": decoded["format_valid"], "decode_error": decoded["error"], "calls": [], "responses": []}
        if not decoded["format_valid"] or not decoded["calls"]:
            self.stop_reason = _classify_stop(raw, decoded)
            self.steps.append(record)
            return
        calls = []
        for call in decoded["calls"]:
            name = str(call.get("name", ""))
            arguments = call.get("arguments") if isinstance(call.get("arguments"), dict) else {}
            calls.append({"name": name, "arguments": arguments})
        strings, responses = [], []
        for call in calls:
            if call["name"] in self.function_names and self.env.known_method(call["name"]) and re.fullmatch(r"[A-Za-z_]\w*", call["name"]):
                strings.append(call_to_python(call))
                responses.append(None)
            else:
                strings.append(None)
                responses.append(f"{ERROR_PREFIX} unknown function {call['name']!r}")
        executed = self.env.execute([s for s in strings if s is not None])
        it = iter(executed)
        responses = [r if r is not None else next(it) for r in responses]
        tool_calls, tool_messages = [], []
        for call, response in zip(calls, responses, strict=True):
            self.call_counter += 1
            call_id = f"call_{self.call_counter:04d}"
            tool_calls.append({"id": call_id, "type": "function", "function": {"name": call["name"], "arguments": json.dumps(call["arguments"], ensure_ascii=False, sort_keys=True, separators=(",", ":"))}})
            tool_messages.append({"role": "tool", "tool_call_id": call_id, "name": call["name"], "content": canonical_json(normalize_result(response))})
            signature = canonical_json({"name": call["name"], "arguments": call["arguments"]})
            self.rollout_calls.append({"call": call, "response": response, "error": response.startswith(ERROR_PREFIX), "redundant_recall": signature in self.executed_signatures})
            self.executed_signatures.add(signature)
            self.rollout_responses.append(response)
        # BFCL-style history: one assistant message carrying all parallel calls, then their results
        self.messages.append({"role": "assistant", "content": "", "tool_calls": tool_calls})
        self.messages.extend(tool_messages)
        record["calls"] = calls
        record["responses"] = responses
        self.steps.append(record)
        if all(r.startswith(ERROR_PREFIX) for r in responses):
            self.consecutive_error_steps += 1
        else:
            self.consecutive_error_steps = 0
        if self.consecutive_error_steps >= max_consecutive_error_steps:
            self.stop_reason = "error_loop"
        elif len(self.steps) >= max_steps:
            self.stop_reason = "budget"

    def score(self, truth_env: Environment, truth_turn_responses: list[str]) -> dict[str, Any]:
        state = compare_states(self.env, truth_env)
        coverage = responses_cover(truth_turn_responses, self.history_responses + self.rollout_responses)
        n_calls = len(self.rollout_calls)
        n_target = len(self.pair["target_calls"])
        success = bool(state["match"] and coverage["match"])
        return {
            "pair_id": self.pair["pair_id"],
            "task_id": self.pair["task_id"],
            "stratum": self.pair["stratum"],
            "side": self.side,
            "turn_success": success,
            "state_match": state["match"],
            "response_coverage": coverage["match"],
            "differing_attributes": state["differing_attributes"],
            "stop_reason": self.stop_reason,
            "premature_termination": bool(self.stop_reason in {"answer", "empty_calls"} and not success),
            "steps": len([s for s in self.steps if s["calls"]]),
            "n_calls": n_calls,
            "n_target_calls": n_target,
            "extra_calls": n_calls - n_target,
            "n_error_calls": sum(1 for c in self.rollout_calls if c["error"]),
            "n_redundant_recalls": sum(1 for c in self.rollout_calls if c["redundant_recall"]),
            "history_replay_consistent": self.history_replay_consistent,
            "call_sequence": [call_to_python(c["call"]) for c in self.rollout_calls],
            "first_raw": self.first_raw,
            "final_raw": self.steps[-1]["raw"] if self.steps else None,
            "trace": self.steps,
        }


def _oracle_policy(order: str) -> Callable[[Trajectory], str]:
    def policy(traj: Trajectory) -> str:
        remaining = [c for c in traj.pair["target_calls"] if canonical_json(parse_call_expression(c, traj.functions)) not in traj.executed_signatures]
        if not remaining:
            return "All requested operations are complete."
        parsed = [parse_call_expression(c, traj.functions) for c in remaining]
        if order == "reversed":
            parsed = parsed[::-1]
        chosen = parsed if order == "parallel" else parsed[:1]
        return json.dumps(chosen, ensure_ascii=False)
    return policy


POLICIES: dict[str, Callable[[Trajectory], str]] = {
    "oracle": _oracle_policy("forward"),
    "oracle_reversed": _oracle_policy("reversed"),
    "oracle_parallel": _oracle_policy("parallel"),
    "answer": lambda traj: "Done. Let me know if you need anything else.",
}
