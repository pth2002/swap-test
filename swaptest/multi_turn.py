"""Multi-turn rollouts from both orders, and the models' own parallel calls in both logging orders (Tables 1, 2 and 6).

    python -m swaptest.multi_turn --unit certified_hammer21_7b --output runs/multi_turn/hammer21_7b
    python -m swaptest.multi_turn --unit own_calls_hammer21_7b --output runs/own_parallel_calls/hammer21_7b
    python -m swaptest.multi_turn --config configs/multi_turn_api_repeat.json --unit certified_gpt_6_1_sol --output runs/api/gpt_6_1_sol
    python -m swaptest.multi_turn --unit certified_hammer21_7b --policy oracle --output runs/check      (no model, CPU only)

certified   Each of the 233 pairs is rolled forward from h_uv, from h_vu and from a second copy of h_uv ("uv_rep").

own_calls   Every turn of the 200 tasks starts from its reference prefix and continues with the model's own calls and
            real returns. The turn branches at the first response with two or more calls that commute from the current
            state. The branches log the results in call order, in reverse order ("reversed"), and in call order again
            ("call_order_rep"), and all branches continue to the end of the turn.
"""
from __future__ import annotations

import argparse
import copy
import json
import re
from pathlib import Path
from typing import Any, Callable

from .adapters import NATIVE_ADAPTERS
from .calls import blueprint_to_messages, load_multiturn_functions, parse_call_expression
from .common import read_json, read_jsonl, resolve, write_json, write_jsonl
from .environment import POLICIES, Environment, Trajectory, _classify_stop, bfcl_utils, call_to_python, compare_states, responses_cover
from .multi_turn_pairs import ERROR_PREFIX, canonical_json, normalize_result
from .runtime import HAMMER_FORMAT, HAMMER_TASK, _hammer_tools, decode_tool_calls, format_prompt


PARSE_ADAPTER = {"qwen3_nothink": "qwen_fc", "qwen25_fc": "qwen_fc", "api_openai": "hammer"}

NAME_RE = re.compile(r"[A-Za-z_]\w*")


def _hammer_prompt_fenced(messages: list[dict[str, Any]], functions: list[dict[str, Any]]) -> str:
    """Hammer renderer whose assistant tool-call turns carry the ``` fences Hammer emits."""
    content = (
        f"[BEGIN OF TASK INSTRUCTION]\n{HAMMER_TASK}\n[END OF TASK INSTRUCTION]\n\n"
        f"[BEGIN OF AVAILABLE TOOLS]\n{json.dumps(_hammer_tools(functions))}\n"
        f"[END OF AVAILABLE TOOLS]\n\n[BEGIN OF FORMAT INSTRUCTION]\n"
        f"{HAMMER_FORMAT}\n[END OF FORMAT INSTRUCTION]\n\n"
    )
    prompt = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n" f"<|im_start|>user\n{content}<|im_end|>\n"
    for message in messages:
        role = message["role"]
        if message.get("tool_calls"):
            calls = []
            for tool_call in message["tool_calls"]:
                function = tool_call["function"]
                arguments = function["arguments"]
                if isinstance(arguments, str):
                    arguments = json.loads(arguments)
                calls.append({"name": function["name"], "arguments": arguments})
            body = "```\n" + json.dumps(calls) + "\n```"
        else:
            body = str(message["content"])
        prompt += f"<|im_start|>{role}\n{body}<|im_end|>\n"
    return prompt + "<|im_start|>assistant\n"


def _arguments_as_dicts(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = copy.deepcopy(messages)
    for message in out:
        for tool_call in message.get("tool_calls") or []:
            arguments = tool_call["function"]["arguments"]
            if isinstance(arguments, str):
                tool_call["function"]["arguments"] = json.loads(arguments)
    return out


def _split_parallel(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Serialize an assistant message with several calls as consecutive single-call entries, each
    followed by its own result (matched by tool_call_id). Single-call messages are unchanged."""
    out: list[dict[str, Any]] = []
    i, n = 0, len(messages)
    while i < n:
        message = messages[i]
        calls = message.get("tool_calls") or []
        if message.get("role") == "assistant" and len(calls) > 1:
            j = i + 1
            results: dict[str, dict[str, Any]] = {}
            while j < n and messages[j].get("role") == "tool":
                results[str(messages[j].get("tool_call_id"))] = messages[j]
                j += 1
            for call in calls:
                out.append({**message, "tool_calls": [call]})
                if str(call.get("id")) in results:
                    out.append(results[str(call.get("id"))])
            i = j
        else:
            out.append(message)
            i += 1
    return out


def render(spec: dict[str, Any], tokenizer: Any, messages: list[dict[str, Any]], functions: list[dict[str, Any]]) -> Any:
    adapter = spec["adapter"]
    if adapter == "api_openai":
        # API models receive native messages and tools; the backend converts them
        return (messages, functions)
    if adapter in NATIVE_ADAPTERS:
        # these renderers accept one call per assistant message
        messages = _split_parallel(messages)
    if adapter == "hammer" and spec.get("history_format") == "hammer_fenced":
        return _hammer_prompt_fenced(messages, functions)
    if adapter == "qwen3_nothink":
        return tokenizer.apply_chat_template(messages, tools=functions, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    if adapter == "qwen25_fc":
        return tokenizer.apply_chat_template(_arguments_as_dicts(messages), tools=functions, tokenize=False, add_generation_prompt=True)
    return format_prompt(adapter, tokenizer, messages, functions)


def parse_adapter(spec: dict[str, Any]) -> str:
    return PARSE_ADAPTER.get(spec["adapter"], spec["adapter"])


def signature(raw: str | None, adapter: str) -> str:
    """Canonical decision signature (any adapter)."""
    if raw is None:
        return "none"
    decoded = decode_tool_calls(raw, adapter)
    if decoded["format_valid"]:
        calls = decoded["calls"]
        if not calls:
            return "no_tool:[]"
        normalized = sorted(({"name": str(c["name"]), "arguments": c["arguments"]} for c in calls), key=canonical_json)
        return "tools:" + canonical_json(normalized)
    return "text:" + re.sub(r"\s+", " ", raw).strip().casefold()


def load_model_for_unit(spec: dict[str, Any], quant: str, quantization: dict[str, Any]) -> tuple[Any, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    trust = bool(spec.get("trust_remote_code", False))
    tokenizer = AutoTokenizer.from_pretrained(spec["repo_id"], revision=spec["revision"], use_fast=True, trust_remote_code=trust, **dict(spec.get("tokenizer_kwargs", {})))
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    kwargs: dict[str, Any] = {"revision": spec["revision"], "device_map": {"": 0}, "low_cpu_mem_usage": True, "attn_implementation": "sdpa", "trust_remote_code": trust}
    if quant == "nf4":
        dtype = getattr(torch, quantization["bnb_4bit_compute_dtype"])
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=bool(quantization["load_in_4bit"]),
            bnb_4bit_quant_type=quantization["bnb_4bit_quant_type"],
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=bool(quantization["bnb_4bit_use_double_quant"]),
        )
        kwargs["dtype"] = dtype
    elif quant == "bf16":
        kwargs["dtype"] = torch.bfloat16
    else:
        raise ValueError(f"Unknown quantization mode: {quant}")
    model = AutoModelForCausalLM.from_pretrained(spec["repo_id"], **kwargs)
    model.eval()
    return model, tokenizer


def make_generator(model: Any, tokenizer: Any, *, batch_size: int, max_new_tokens: int, skip_special_tokens: bool, label: str) -> Callable[[list[str]], list[dict[str, Any]]]:
    """Greedy generation identical to runtime.generate_texts, plus per-output log-probabilities."""
    import torch

    stop_ids: set[int] = set()
    for value in (tokenizer.eos_token_id, tokenizer.pad_token_id, getattr(model.generation_config, "eos_token_id", None)):
        if isinstance(value, int):
            stop_ids.add(value)
        elif isinstance(value, (list, tuple)):
            stop_ids.update(int(v) for v in value)

    def generate(prompts: list[str]) -> list[dict[str, Any]]:
        outputs: list[dict[str, Any]] = []
        for start in range(0, len(prompts), batch_size):
            chunk = prompts[start : start + batch_size]
            outputs.extend(generate_chunk_safe(chunk))
            print(f"{label}: {min(start + len(chunk), len(prompts))}/{len(prompts)}", flush=True)
        return outputs

    def generate_chunk_safe(chunk: list[str]) -> list[dict[str, Any]]:
        """Generate one batch; on CUDA out-of-memory split the batch in halves (recorded per output)."""
        try:
            return generate_chunk(chunk)
        except torch.OutOfMemoryError:
            pass
        # Retry outside the except block so the failed attempt's tensors (held by the traceback) are released.
        import gc
        gc.collect()
        torch.cuda.empty_cache()
        if len(chunk) == 1:
            raise RuntimeError("CUDA out of memory on a single prompt")
        half = len(chunk) // 2
        if True:
            outs = generate_chunk_safe(chunk[:half]) + generate_chunk_safe(chunk[half:])
            for out in outs:
                out["oom_split"] = True
            return outs

    def generate_chunk(chunk: list[str]) -> list[dict[str, Any]]:
        outputs: list[dict[str, Any]] = []
        if True:
            encoded = tokenizer(chunk, padding=True, return_tensors="pt")
            encoded = {k: v.to(model.device) for k, v in encoded.items()}
            width = encoded["input_ids"].shape[1]
            with torch.inference_mode():
                result = model.generate(**encoded, do_sample=False, max_new_tokens=max_new_tokens, pad_token_id=tokenizer.pad_token_id, output_scores=True, return_dict_in_generate=True)
            sequences = result.sequences
            n_rows = sequences.shape[0]
            sums = [0.0] * n_rows
            counts = [0] * n_rows
            first = [None] * n_rows
            first_top1 = [None] * n_rows
            done = [False] * n_rows
            for t, scores in enumerate(result.scores):
                logp = torch.log_softmax(scores.float(), dim=-1)
                chosen = sequences[:, width + t]
                chosen_lp = logp.gather(1, chosen[:, None]).squeeze(1).tolist()
                top1 = logp.max(dim=-1).values.tolist()
                ids = chosen.tolist()
                for row in range(n_rows):
                    if done[row]:
                        continue
                    if t == 0:
                        first[row] = float(chosen_lp[row])
                        first_top1[row] = float(top1[row])
                    if ids[row] in stop_ids:
                        done[row] = True
                        continue
                    sums[row] += float(chosen_lp[row])
                    counts[row] += 1
            for row in range(n_rows):
                text = tokenizer.decode(sequences[row, width:], skip_special_tokens=skip_special_tokens)
                outputs.append({
                    "text": text,
                    "n_tokens": counts[row],
                    "sum_logprob": sums[row],
                    "mean_logprob": (sums[row] / counts[row]) if counts[row] else None,
                    "first_token_logprob": first[row],
                    "first_token_top1_logprob": first_top1[row],
                    "truncated": not done[row],
                })
            del result, sequences
        return outputs

    return generate


def clone_env(env: Environment) -> Environment:
    new = object.__new__(Environment)
    new._utils = env._utils
    new.instances = {name: copy.deepcopy(inst) for name, inst in env.instances.items()}
    new._namespace = {f"inst_{name.lower()}": inst for name, inst in new.instances.items()}
    new._method_to_var = dict(env._method_to_var)
    return new


def _norm(result: str) -> str:
    return canonical_json(normalize_result(result))


class OwnCallsTrajectory:
    def __init__(self, *, task: dict[str, Any], turn: int, functions: list[dict[str, Any]], env: Environment, messages: list[dict[str, Any]], prefix_signatures: set[str], call_counter: int) -> None:
        self.task_id = task["id"]
        self.turn = turn
        self.group_id = f"{task['id']}:{turn}"
        self.branch = "root"
        self.involved_classes = list(task["involved_classes"])
        self.functions = functions
        self.function_names = {str(f["name"]) for f in functions}
        self.env = env
        self.messages = messages
        self.executed_signatures = set(prefix_signatures)
        self.call_counter = call_counter
        self.steps: list[dict[str, Any]] = []
        self.rollout_calls: list[dict[str, Any]] = []
        self.rollout_responses: list[str] = []
        self.stop_reason: str | None = None
        self.consecutive_error_steps = 0
        self.branch_step: int | None = None
        self.branch_info: dict[str, Any] | None = None
        self.parallel_steps: list[dict[str, Any]] = []

    @property
    def active(self) -> bool:
        return self.stop_reason is None

    def fork(self, env: Environment, branch: str) -> "OwnCallsTrajectory":
        other = copy.copy(self)
        other.env = env
        other.branch = branch
        other.messages = copy.deepcopy(self.messages)
        other.executed_signatures = set(self.executed_signatures)
        other.steps = copy.deepcopy(self.steps)
        other.rollout_calls = copy.deepcopy(self.rollout_calls)
        other.rollout_responses = list(self.rollout_responses)
        other.parallel_steps = copy.deepcopy(self.parallel_steps)
        other.branch_info = copy.deepcopy(self.branch_info)
        return other

    def _log(self, calls: list[dict[str, Any]], responses: list[str], order: list[int]) -> None:
        for index in order:
            call, response = calls[index], responses[index]
            self.call_counter += 1
            call_id = f"call_{self.call_counter:04d}"
            arguments = json.dumps(call["arguments"], ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            self.messages.append({"role": "assistant", "content": "", "tool_calls": [{"id": call_id, "type": "function", "function": {"name": call["name"], "arguments": arguments}}]})
            self.messages.append({"role": "tool", "tool_call_id": call_id, "name": call["name"], "content": _norm(response)})
            sig = canonical_json({"name": call["name"], "arguments": call["arguments"]})
            self.rollout_calls.append({"call": call, "response": response, "error": response.startswith(ERROR_PREFIX), "redundant_recall": sig in self.executed_signatures})
            self.executed_signatures.add(sig)
            self.rollout_responses.append(response)

    def _finish_step(self, responses: list[str], max_steps: int, max_err: int) -> None:
        if all(r.startswith(ERROR_PREFIX) for r in responses):
            self.consecutive_error_steps += 1
        else:
            self.consecutive_error_steps = 0
        if self.consecutive_error_steps >= max_err:
            self.stop_reason = "error_loop"
        elif len(self.steps) >= max_steps:
            self.stop_reason = "budget"

    def step(self, out: dict[str, Any], adapter: str, *, max_steps: int, max_err: int, allow_branch: bool) -> list["OwnCallsTrajectory"]:
        raw = out["text"]
        decoded = decode_tool_calls(raw, adapter)
        gen = {k: v for k, v in out.items() if k != "text"}
        record: dict[str, Any] = {"raw": raw, "gen": gen, "format_valid": decoded["format_valid"], "calls": [], "responses": [], "logged_order": []}
        if not decoded["format_valid"] or not decoded["calls"]:
            self.stop_reason = _classify_stop(raw, decoded)
            self.steps.append(record)
            return []
        calls = [{"name": str(c.get("name", "")), "arguments": c.get("arguments") if isinstance(c.get("arguments"), dict) else {}} for c in decoded["calls"]]
        known = [c["name"] in self.function_names and self.env.known_method(c["name"]) and bool(NAME_RE.fullmatch(c["name"])) for c in calls]
        record["calls"] = calls
        if len(calls) >= 2:
            info: dict[str, Any] = {"step": len(self.steps), "k": len(calls), "all_known": all(known)}
            if all(known):
                strings = [call_to_python(c) for c in calls]
                env_a = clone_env(self.env)
                res_a = env_a.execute(strings)
                env_b = clone_env(self.env)
                res_b = env_b.execute(strings[::-1])[::-1]
                info["errors"] = any(r.startswith(ERROR_PREFIX) for r in res_a)
                info["returns_equal"] = [_norm(r) for r in res_a] == [_norm(r) for r in res_b]
                info["state_equal"] = compare_states(env_a, env_b)["match"]
                info["commute"] = bool(not info["errors"] and info["returns_equal"] and info["state_equal"])
                self.parallel_steps.append(info)
                if allow_branch and self.branch_step is None and info["commute"]:
                    order = list(range(len(calls)))
                    self.branch_step = len(self.steps)
                    self.branch_info = {"step": len(self.steps), "k": len(calls), "calls": [call_to_python(c) for c in calls]}
                    rep = self.fork(clone_env(env_a), "call_order_rep")
                    rev = self.fork(env_b, "reversed")
                    self.branch = "call_order"
                    self.env = env_a
                    for traj, logged in ((self, order), (rep, order), (rev, order[::-1])):
                        traj._log(calls, res_a, logged)
                        rec = copy.deepcopy(record)
                        rec["responses"] = res_a
                        rec["logged_order"] = logged
                        traj.steps.append(rec)
                        traj._finish_step(res_a, max_steps, max_err)
                    return [rep, rev]
            else:
                self.parallel_steps.append(info)
        responses: list[str] = []
        for call, ok in zip(calls, known, strict=True):
            if ok:
                responses.append(self.env.execute([call_to_python(call)])[0])
            else:
                responses.append(f"{ERROR_PREFIX} unknown function {call['name']!r}")
        order = list(range(len(calls)))
        self._log(calls, responses, order)
        record["responses"] = responses
        record["logged_order"] = order
        self.steps.append(record)
        self._finish_step(responses, max_steps, max_err)
        return []

    def score(self, truth_env: Environment, truth_responses: list[str]) -> dict[str, Any]:
        state = compare_states(self.env, truth_env)
        coverage = responses_cover(truth_responses, self.rollout_responses)
        success = bool(state["match"] and coverage["match"])
        after = self.steps[self.branch_step + 1 :] if self.branch_step is not None else []
        return {
            "group_id": self.group_id, "task_id": self.task_id, "turn": self.turn, "branch": self.branch,
            "involved_classes": self.involved_classes,
            "turn_success": success, "state_match": state["match"], "response_coverage": coverage["match"],
            "stop_reason": self.stop_reason,
            "n_calls": len(self.rollout_calls), "n_target_calls": len(truth_responses),
            "n_error_calls": sum(1 for c in self.rollout_calls if c["error"]),
            "n_redundant_recalls": sum(1 for c in self.rollout_calls if c["redundant_recall"]),
            "branch_step": self.branch_step, "branch_info": self.branch_info,
            "parallel_steps": self.parallel_steps,
            "first_raw_after_branch": after[0]["raw"] if after else None,
            "calls_after_branch": [call_to_python(c) for s in after for c in s["calls"]],
            "call_sequence": [call_to_python(c["call"]) for c in self.rollout_calls],
            "trace": self.steps,
        }


def build_own_calls(config: dict[str, Any], utils: Any, *, limit: int | None) -> tuple[list[OwnCallsTrajectory], dict[str, tuple[Environment, list[str]]]]:
    inputs = config["inputs"]
    tasks = read_jsonl(inputs["multi_turn_prompt"])
    answers = {row["id"]: row["ground_truth"] for row in read_jsonl(inputs["multi_turn_answer"])}
    doc_root = resolve(inputs["function_doc_root"])
    if limit:
        tasks = tasks[:limit]
    trajs: list[OwnCallsTrajectory] = []
    truths: dict[str, tuple[Environment, list[str]]] = {}
    for task in tasks:
        functions = load_multiturn_functions(list(task["involved_classes"]), doc_root)
        truth = answers[task["id"]]
        for turn in range(len(task["question"])):
            if not truth[turn]:
                continue
            env = Environment(utils, task["initial_config"], task["involved_classes"])
            blueprint: list[dict[str, Any]] = []
            counter = 0
            signatures: set[str] = set()
            for prev in range(turn):
                for msg in task["question"][prev]:
                    blueprint.append({"role": "user", "content": msg["content"]})
                results = env.execute(list(truth[prev]))
                for call, result in zip(truth[prev], results, strict=True):
                    counter += 1
                    cid = f"call_{counter:04d}"
                    blueprint.append({"role": "assistant_tool_call", "call": call, "tool_call_id": cid})
                    blueprint.append({"role": "tool_result", "content": _norm(result), "tool_call_id": cid})
                    signatures.add(canonical_json(parse_call_expression(call, functions)))
            for msg in task["question"][turn]:
                blueprint.append({"role": "user", "content": msg["content"]})
            messages = blueprint_to_messages(blueprint, functions)
            trajs.append(OwnCallsTrajectory(task=task, turn=turn, functions=functions, env=env, messages=messages, prefix_signatures=signatures, call_counter=counter))
            truth_env = Environment(utils, task["initial_config"], task["involved_classes"])
            for prev in range(turn):
                truth_env.execute(list(truth[prev]))
            truths[f"{task['id']}:{turn}"] = (truth_env, truth_env.execute(list(truth[turn])))
    return trajs, truths


def build_certified(config: dict[str, Any], utils: Any, sides: list[str], *, limit: int | None, task_ids: set[str] | None = None) -> tuple[list[Trajectory], dict[str, tuple[Environment, list[str]]]]:
    inputs = config["inputs"]
    pairs = read_json(inputs["multi_turn_pairs"])
    tasks = {row["id"]: row for row in read_jsonl(inputs["multi_turn_prompt"])}
    answers = {row["id"]: row for row in read_jsonl(inputs["multi_turn_answer"])}
    doc_root = resolve(inputs["function_doc_root"])
    if task_ids is not None:
        pairs = [pair for pair in pairs if pair["task_id"] in task_ids]
    if limit:
        pairs = pairs[:limit]
    trajs: list[Trajectory] = []
    truths: dict[str, tuple[Environment, list[str]]] = {}
    for pair in pairs:
        task = tasks[pair["task_id"]]
        functions = load_multiturn_functions(list(task["involved_classes"]), doc_root)
        ground_truth = answers[pair["task_id"]]["ground_truth"]
        turn = int(pair["target_turn"])
        key = f"{pair['task_id']}:{turn}"
        if key not in truths:
            env = Environment(utils, task["initial_config"], task["involved_classes"])
            for t in range(turn):
                env.execute(list(ground_truth[t]))
            truths[key] = (env, env.execute(list(ground_truth[turn])))
        p = dict(pair)
        for side in sides:  # "uv_rep", "vu_rep", "uv_s1", ... are copies of the two histories
            p[f"history_{side}"] = pair[f"history_{side.split('_')[0]}"]
        for side in sides:
            trajs.append(Trajectory(pair=p, side=side, task=task, functions=functions, utils=utils))
    return trajs, truths


def run_loop(trajs: list[Any], *, spec: dict[str, Any], tokenizer: Any, generate: Callable[[list[str]], list[dict[str, Any]]], max_steps: int, max_err: int, own_calls: bool, label: str) -> None:
    adapter = parse_adapter(spec)
    round_index = 0
    while True:
        active = [t for t in trajs if t.active]
        if not active:
            break
        round_index += 1
        prompts = [render(spec, tokenizer, t.messages, t.functions) for t in active]
        outs = generate(prompts)
        new: list[Any] = []
        for traj, out in zip(active, outs, strict=True):
            if own_calls:
                new.extend(traj.step(out, adapter, max_steps=max_steps, max_err=max_err, allow_branch=True))
            else:
                traj.step(out["text"], adapter, max_steps=max_steps, max_consecutive_error_steps=max_err)
                traj.steps[-1]["gen"] = {k: v for k, v in out.items() if k != "text"}
        trajs.extend(new)
        print(f"[{label}] round {round_index}: {len(active)} active -> {sum(t.active for t in trajs)} active (+{len(new)} branches)", flush=True)


def _own_calls_oracle(mode: str) -> Callable[[Any], str]:
    def policy(traj: Any) -> str:
        truth = traj._truth_calls
        done = {canonical_json(parse_call_expression(c, traj.functions)) for c in [call_to_python(x["call"]) for x in traj.rollout_calls]}
        remaining = [c for c in truth if canonical_json(parse_call_expression(c, traj.functions)) not in done]
        if not remaining:
            return "All requested operations are complete."
        parsed = [parse_call_expression(c, traj.functions) for c in remaining]
        if mode == "parallel":
            return json.dumps(parsed)
        if mode == "parallel2_stop_reversed":
            if traj.branch == "reversed":
                return "Done."
            return json.dumps(parsed[:2] if traj.branch_step is None else parsed[:1])
        return json.dumps(parsed[:1])
    return policy

OWN_CALLS_POLICIES = {"oracle_parallel": _own_calls_oracle("parallel"), "oracle_sequential": _own_calls_oracle("sequential"), "oracle_parallel2_stop_reversed": _own_calls_oracle("parallel2_stop_reversed")}


def run_unit(config: dict[str, Any], unit_name: str, *, output: Path, limit: int | None = None, policy: str | None = None) -> int:
    unit = config["units"][unit_name]
    own_calls = unit["experiment"] == "own_calls"
    utils = bfcl_utils()
    if own_calls:
        trajs, truths = build_own_calls(config, utils, limit=limit)
    else:
        trajs, truths = build_certified(config, utils, unit["sides"], limit=limit)
    tokenizer = None
    info: dict[str, Any] = {"unit": unit_name, **unit, "rollout": config["rollout"]}
    if policy:
        spec = {"adapter": "hammer"}
        if own_calls:
            answers = {row["id"]: row["ground_truth"] for row in read_jsonl(config["inputs"]["multi_turn_answer"])}
            for t in trajs:
                t._truth_calls = list(answers[t.task_id][t.turn])
        fn = (OWN_CALLS_POLICIES if own_calls else POLICIES)[policy]
        generate = lambda prompts: [{"text": fn(t)} for t in [x for x in trajs if x.active]]  # noqa: E731
        info["policy"] = policy
    else:
        spec = {**config["models"][unit["model"]], "history_format": unit.get("history_format", "default")}
        info["model_spec"] = spec
        if spec["adapter"] == "api_openai":
            from .api_backend import APIGenerator
            generate = APIGenerator(spec, log_path=resolve(output) / "api_log.jsonl", label=unit_name).generate
        else:
            gen = {**config["generation"], **unit.get("generation", {})}
            model, tokenizer = load_model_for_unit(spec, unit.get("quant", "nf4"), config["quantization"])
            generate = make_generator(model, tokenizer, batch_size=int(gen["batch_size"]), max_new_tokens=int(gen["max_new_tokens"]),
                                      skip_special_tokens=spec["adapter"] not in NATIVE_ADAPTERS, label=unit_name)
            info["generation"] = gen
    run_loop(trajs, spec=spec, tokenizer=tokenizer, generate=generate, max_steps=int(config["rollout"]["max_steps"]),
             max_err=int(config["rollout"]["max_consecutive_error_steps"]), own_calls=own_calls, label=unit_name)
    rows = []
    for t in trajs:
        key = t.group_id if own_calls else f"{t.pair['task_id']}:{int(t.pair['target_turn'])}"
        rows.append(t.score(*truths[key]))
    write_jsonl(output / "rollouts.jsonl", rows)
    write_json(output / "run.json", info)
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("configs/multi_turn.json"))
    parser.add_argument("--unit", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=None, help="only the first N pairs or tasks")
    parser.add_argument("--policy", default=None, help="scripted policy instead of a model, for a check on the CPU")
    args = parser.parse_args()
    n = run_unit(read_json(args.config), args.unit, output=args.output, limit=args.limit, policy=args.policy)
    print(f"{n} trajectories written to {args.output}")


if __name__ == "__main__":
    main()
