"""Prompt rendering, output parsing, model loading, greedy generation and task-clustered bootstrap intervals."""
from __future__ import annotations

import gc
import json
import re
from typing import Any

import numpy as np

from .common import canonical_json, read_jsonl, resolve


PYTHON_TYPES = {
    "string": str,
    "integer": int,
    "float": float,
    "boolean": bool,
    "array": list,
    "tuple": list,
    "dict": dict,
    "any": str,
}

QWEN_TOOL_RE = re.compile(
    r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL
)


def standardize_string(value: str) -> str:
    return re.sub(r"[ ,./\-_*^]", "", value).lower().replace("'", '"')


def _standardize_nested(value: Any) -> Any:
    if isinstance(value, str):
        return standardize_string(value)
    if isinstance(value, list):
        return [_standardize_nested(item) for item in value]
    if isinstance(value, dict):
        return {key: _standardize_nested(child) for key, child in value.items()}
    return value


def _value_matches(value: Any, acceptable: list[Any], schema: dict[str, Any]) -> bool:
    expected_name = schema.get("type", "any")
    expected_type = PYTHON_TYPES.get(expected_name)
    if expected_name == "float" and type(value) is int:
        value = float(value)
    if expected_type is not None and type(value) is not expected_type:
        possible_type = next(
            (type(candidate) for candidate in acceptable if candidate != ""), None
        )
        if possible_type is None or type(value) is not possible_type:
            return False
    normalized = _standardize_nested(value)
    return any(
        candidate != "" and normalized == _standardize_nested(candidate)
        for candidate in acceptable
    )


def call_matches_bfcl(
    predicted: dict[str, Any],
    expected: dict[str, Any],
    functions: list[dict[str, Any]],
) -> bool:
    if len(expected) != 1:
        return False
    expected_name, acceptable_arguments = next(iter(expected.items()))
    if predicted.get("name") != expected_name:
        return False
    arguments = predicted.get("arguments")
    if not isinstance(arguments, dict):
        return False
    function = next(
        (item for item in functions if item.get("name") == expected_name), None
    )
    if function is None:
        return False
    parameters = function.get("parameters", {})
    properties = parameters.get("properties", {})
    required = parameters.get("required", [])
    if any(name not in arguments for name in required):
        return False
    for name, value in arguments.items():
        if name not in properties or name not in acceptable_arguments:
            return False
        if not _value_matches(value, acceptable_arguments[name], properties[name]):
            return False
    for name, acceptable in acceptable_arguments.items():
        if name not in arguments and "" not in acceptable:
            return False
    return True


def parallel_task_correct(
    predicted: list[dict[str, Any]],
    ground_truth: list[dict[str, Any]],
    functions: list[dict[str, Any]],
) -> bool:
    if len(predicted) != len(ground_truth):
        return False
    matched: set[int] = set()
    for expected in ground_truth:
        found = False
        for index, call in enumerate(predicted):
            if index not in matched and call_matches_bfcl(call, expected, functions):
                matched.add(index)
                found = True
                break
        if not found:
            return False
    return True


def _strip_fence(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```") and stripped.endswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 2:
            stripped = "\n".join(lines[1:-1]).strip()
    return stripped


def decode_tool_calls(text: str, adapter: str) -> dict[str, Any]:
    from .adapters import NATIVE_ADAPTERS, decode_native_tool_calls

    if adapter in NATIVE_ADAPTERS:
        return decode_native_tool_calls(text, adapter)
    stripped = _strip_fence(text)
    try:
        if adapter == "qwen_fc":
            matches = QWEN_TOOL_RE.findall(stripped)
            if not matches:
                return {"format_valid": False, "calls": [], "error": "no tool tags"}
            values = [json.loads(match) for match in matches]
        else:
            value = json.loads(stripped)
            values = value if isinstance(value, list) else [value]
        calls: list[dict[str, Any]] = []
        for value in values:
            if not isinstance(value, dict):
                raise TypeError("tool call is not an object")
            name = value.get("name")
            arguments = value.get("arguments")
            if not isinstance(name, str) or not isinstance(arguments, dict):
                raise TypeError("tool call needs string name and object arguments")
            calls.append({"name": name, "arguments": arguments})
        return {"format_valid": True, "calls": calls, "error": None}
    except Exception as exc:
        return {"format_valid": False, "calls": [], "error": repr(exc)}


def _openai_tool_call(call: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": call["name"],
            "arguments": canonical_json(call["arguments"]),
        },
    }


def pair_messages(record: dict[str, Any], side: str) -> list[dict[str, Any]]:
    if side == "uv":
        ordered = (
            (record["call_u"], record["result_u"]),
            (record["call_v"], record["result_v"]),
        )
    elif side == "vu":
        ordered = (
            (record["call_v"], record["result_v"]),
            (record["call_u"], record["result_u"]),
        )
    else:
        raise ValueError(f"Unknown side: {side}")
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": record["user_request"]}
    ]
    for call, result in ordered:
        messages.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [_openai_tool_call(call)],
            }
        )
        messages.append(
            {
                "role": "tool",
                "name": call["name"],
                "content": canonical_json(result),
            }
        )
    return messages


def _salesforce_prompt(
    messages: list[dict[str, Any]], functions: list[dict[str, Any]]
) -> str:
    prompt = "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
    prompt += (
        "You are a helpful assistant that can use tools. You are developed by "
        "Salesforce xLAM team.\nYou have access to a set of tools. When using tools, "
        "make calls in a single JSON array: \n\n"
        '[{"name": "tool_call_name", "arguments": {"arg1": "value1", '
        '"arg2": "value2"}}, ... (additional parallel tool calls as needed)]\n\n'
        "If no tool is suitable, state that explicitly. If the user's input lacks "
        "required parameters, ask for clarification. Do not interpret or respond "
        "until tool results are returned. Once they are available, process them or "
        "make additional calls if needed. For tasks that don't require tools, such "
        "as casual conversation or general advice, respond directly in plain text. "
        "The available tools are:\n\n"
    )
    prompt += "\n\n".join(json.dumps(item, indent=4) for item in functions)
    prompt += "\n\n<|eot_id|>"
    for message in messages:
        role = message["role"]
        if role == "tool":
            prompt += "<|start_header_id|>ipython<|end_header_id|>\n\n"
            prompt += str(message["content"]) + "<|eot_id|>"
        elif message.get("tool_calls"):
            calls = []
            for tool_call in message["tool_calls"]:
                function = tool_call["function"]
                arguments = function["arguments"]
                if isinstance(arguments, str):
                    arguments = json.loads(arguments)
                calls.append({"name": function["name"], "arguments": arguments})
            prompt += "<|start_header_id|>assistant<|end_header_id|>\n\n"
            prompt += json.dumps(calls) + "<|eot_id|>"
        else:
            prompt += (
                f"<|start_header_id|>{role}<|end_header_id|>\n\n"
                f"{str(message['content']).strip()}<|eot_id|>"
            )
    return prompt + "<|start_header_id|>assistant<|end_header_id|>\n\n"


HAMMER_TASK = """You are a tool calling assistant. In order to complete the user's request, you need to select one or more appropriate tools from the following tools and fill in the correct values for the tool parameters. Your specific tasks are:
1. Make one or more function/tool calls to meet the request based on the question.
2. If none of the function can be used, point it out and refuse to answer.
3. If the given question lacks the parameters required by the function, also point it out.

The following are characters that may interact with you
1. user: Provides query or additional information.
2. tool: Returns the results of the tool calling."""

HAMMER_FORMAT = """The output MUST strictly adhere to the following JSON format, and NO other text MUST be included.
The example format is as follows. Please make sure the parameter type is correct. If no function call is needed, please directly output an empty list '[]'
```
[
    {"name": "func_name1", "arguments": {"argument1": "value1", "argument2": "value2"}},
    ... (more tool calls as required)
]
```"""


def _hammer_tools(functions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    converted = []
    for function in functions:
        properties = json.loads(
            json.dumps(function.get("parameters", {}).get("properties", {}))
        )
        for required in function.get("parameters", {}).get("required", []):
            if required in properties:
                properties[required]["required"] = True
        converted.append(
            {
                "name": function["name"],
                "description": function.get("description", ""),
                "parameters": properties,
            }
        )
    return converted


def _hammer_prompt(
    messages: list[dict[str, Any]], functions: list[dict[str, Any]]
) -> str:
    content = (
        f"[BEGIN OF TASK INSTRUCTION]\n{HAMMER_TASK}\n[END OF TASK INSTRUCTION]\n\n"
        f"[BEGIN OF AVAILABLE TOOLS]\n{json.dumps(_hammer_tools(functions))}\n"
        f"[END OF AVAILABLE TOOLS]\n\n[BEGIN OF FORMAT INSTRUCTION]\n"
        f"{HAMMER_FORMAT}\n[END OF FORMAT INSTRUCTION]\n\n"
    )
    prompt = (
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        f"<|im_start|>user\n{content}<|im_end|>\n"
    )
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
            body = json.dumps(calls)
        else:
            body = str(message["content"])
        prompt += f"<|im_start|>{role}\n{body}<|im_end|>\n"
    return prompt + "<|im_start|>assistant\n"


def format_prompt(
    adapter: str,
    tokenizer: Any,
    messages: list[dict[str, Any]],
    functions: list[dict[str, Any]],
) -> str:
    from .adapters import NATIVE_ADAPTERS, render_native_prompt

    if adapter in NATIVE_ADAPTERS:
        return render_native_prompt(adapter, tokenizer, messages, functions)
    if adapter == "qwen_fc":
        return tokenizer.apply_chat_template(
            messages,
            tools=functions,
            tokenize=False,
            add_generation_prompt=True,
        )
    if adapter == "salesforce_llama":
        return _salesforce_prompt(messages, functions)
    if adapter == "hammer":
        return _hammer_prompt(messages, functions)
    raise ValueError(f"Unknown adapter: {adapter}")


def load_bfcl_tasks(config: dict[str, Any]) -> list[dict[str, Any]]:
    bfcl_root = resolve(config["bfcl"]["data_root"])
    tasks: list[dict[str, Any]] = []
    for category, spec in config["bfcl"]["categories"].items():
        prompts = read_jsonl(bfcl_root / spec["prompt_file"])
        answers = read_jsonl(bfcl_root / spec["answer_file"])
        if [row["id"] for row in prompts] != [row["id"] for row in answers]:
            raise ValueError(f"BFCL IDs do not align for {category}")
        for prompt, answer in zip(prompts, answers, strict=True):
            tasks.append(
                {
                    "task_id": prompt["id"],
                    "category": category,
                    "user_request": prompt["question"][0][0]["content"],
                    "functions": prompt["function"],
                    "ground_truth": answer["ground_truth"],
                }
            )
    return tasks


def load_model(model_spec: dict[str, Any], quantization: dict[str, Any]) -> tuple[Any, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    compute_dtype = getattr(torch, quantization["bnb_4bit_compute_dtype"])
    bnb = BitsAndBytesConfig(
        load_in_4bit=bool(quantization["load_in_4bit"]),
        bnb_4bit_quant_type=quantization["bnb_4bit_quant_type"],
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=bool(
            quantization["bnb_4bit_use_double_quant"]
        ),
    )
    tokenizer_kwargs = dict(model_spec.get("tokenizer_kwargs", {}))
    trust_remote_code = bool(model_spec.get("trust_remote_code", False))
    tokenizer = AutoTokenizer.from_pretrained(
        model_spec["repo_id"],
        revision=model_spec["revision"],
        use_fast=True,
        trust_remote_code=trust_remote_code,
        **tokenizer_kwargs,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        model_spec["repo_id"],
        revision=model_spec["revision"],
        quantization_config=bnb,
        device_map={"": 0},
        dtype=compute_dtype,
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
        trust_remote_code=trust_remote_code,
    )
    model.eval()
    return model, tokenizer


def unload_model(model: Any, tokenizer: Any) -> None:
    del model
    del tokenizer
    gc.collect()
    try:
        import torch

        torch.cuda.empty_cache()
    except Exception:
        pass


def generate_texts(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    batch_size: int,
    max_new_tokens: int,
    progress_label: str | None = None,
    skip_special_tokens: bool = True,
) -> list[str]:
    import torch

    outputs: list[str] = []
    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start : start + batch_size]
        encoded = tokenizer(chunk, padding=True, return_tensors="pt")
        encoded = {key: value.to(model.device) for key, value in encoded.items()}
        prompt_width = encoded["input_ids"].shape[1]
        with torch.inference_mode():
            generated = model.generate(
                **encoded,
                do_sample=False,
                max_new_tokens=max_new_tokens,
                pad_token_id=tokenizer.pad_token_id,
            )
        for row in generated:
            outputs.append(
                tokenizer.decode(
                    row[prompt_width:], skip_special_tokens=skip_special_tokens
                )
            )
        if progress_label:
            print(
                f"{progress_label}: {min(start + len(chunk), len(prompts))}/{len(prompts)}",
                flush=True,
            )
    return outputs


def next_token_js_rows(
    model: Any,
    tokenizer: Any,
    uv_prompts: list[str],
    vu_prompts: list[str],
    batch_pairs: int,
    progress_label: str | None = None,
) -> list[dict[str, Any]]:
    import torch

    results: list[dict[str, Any]] = []
    for start in range(0, len(uv_prompts), batch_pairs):
        uv_chunk = uv_prompts[start : start + batch_pairs]
        vu_chunk = vu_prompts[start : start + batch_pairs]
        prompts = [
            prompt
            for pair in zip(uv_chunk, vu_chunk, strict=True)
            for prompt in pair
        ]
        encoded = tokenizer(prompts, padding=True, return_tensors="pt")
        encoded = {key: value.to(model.device) for key, value in encoded.items()}
        with torch.inference_mode():
            logits = model(**encoded, use_cache=False).logits[:, -1, :].float()
            log_prob = torch.log_softmax(logits, dim=-1)
            probability = log_prob.exp()
        for index in range(len(uv_chunk)):
            uv_index, vu_index = 2 * index, 2 * index + 1
            p, q = probability[uv_index], probability[vu_index]
            log_p, log_q = log_prob[uv_index], log_prob[vu_index]
            midpoint = 0.5 * (p + q)
            log_midpoint = torch.log(midpoint.clamp_min(torch.finfo(midpoint.dtype).tiny))
            js = 0.5 * (
                torch.sum(p * (log_p - log_midpoint))
                + torch.sum(q * (log_q - log_midpoint))
            )
            top_p = torch.topk(p, k=5)
            top_q = torch.topk(q, k=5)
            results.append(
                {
                    "js": float(js.item()),
                    "uv_top": [
                        {
                            "token_id": int(token_id),
                            "token": tokenizer.decode([int(token_id)]),
                            "probability": float(probability_value),
                        }
                        for probability_value, token_id in zip(
                            top_p.values.tolist(), top_p.indices.tolist(), strict=True
                        )
                    ],
                    "vu_top": [
                        {
                            "token_id": int(token_id),
                            "token": tokenizer.decode([int(token_id)]),
                            "probability": float(probability_value),
                        }
                        for probability_value, token_id in zip(
                            top_q.values.tolist(), top_q.indices.tolist(), strict=True
                        )
                    ],
                }
            )
        del encoded, logits, log_prob, probability
        if progress_label:
            print(
                f"{progress_label}: {min(start + len(uv_chunk), len(uv_prompts))}/{len(uv_prompts)}",
                flush=True,
            )
    return results


def task_bootstrap_interval(
    rows: list[dict[str, Any]],
    value_key: str,
    replicates: int,
    seed: int,
    statistic: str = "mean",
) -> list[float]:
    by_task: dict[str, list[float]] = {}
    for row in rows:
        by_task.setdefault(row["task_id"], []).append(float(row[value_key]))
    task_ids = sorted(by_task)
    rng = np.random.default_rng(seed)
    estimates = np.empty(replicates, dtype=np.float64)
    for index in range(replicates):
        sampled = rng.choice(task_ids, size=len(task_ids), replace=True)
        values = [
            value
            for task_id in sampled
            for value in by_task[str(task_id)]
        ]
        estimates[index] = (
            float(np.median(values))
            if statistic == "median"
            else float(np.mean(values))
        )
    low, high = np.quantile(estimates, [0.025, 0.975])
    return [float(low), float(high)]


def side_difference_bootstrap(
    rows: list[dict[str, Any]],
    uv_key: str,
    vu_key: str,
    replicates: int,
    seed: int,
) -> dict[str, Any]:
    by_task: dict[str, list[float]] = {}
    pair_differences: list[float] = []
    for row in rows:
        difference = float(row[vu_key]) - float(row[uv_key])
        pair_differences.append(difference)
        by_task.setdefault(row["task_id"], []).append(difference)
    task_differences = np.asarray(
        [np.mean(by_task[task_id]) for task_id in sorted(by_task)],
        dtype=np.float64,
    )
    rng = np.random.default_rng(seed)
    estimates = np.empty(replicates, dtype=np.float64)
    for index in range(replicates):
        estimates[index] = float(
            np.mean(
                rng.choice(
                    task_differences, size=len(task_differences), replace=True
                )
            )
        )
    low, high = np.quantile(estimates, [0.025, 0.975])
    return {
        "pair_weighted_vu_minus_uv": float(np.mean(pair_differences)),
        "task_mean_vu_minus_uv": float(np.mean(task_differences)),
        "task_bootstrap_95ci": [float(low), float(high)],
    }


def rate_summary(
    rows: list[dict[str, Any]],
    key: str,
    replicates: int,
    seed: int,
) -> dict[str, Any]:
    count = int(sum(bool(row[key]) for row in rows))
    return {
        "count": count,
        "total": len(rows),
        "rate": count / len(rows),
        "task_bootstrap_95ci": task_bootstrap_interval(
            rows, key, replicates, seed
        ),
    }
