"""Renderers and parsers in the native tool-call formats of ToolACE-2, watt-tool, Functionary, Granite and Ministral.

Ported from the model handlers of the Berkeley Function Calling Leaderboard (v1.3, Apache License 2.0).
Hammer, xLAM-2 and Qwen3 are handled in runtime.py.
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
from copy import deepcopy
from typing import Any, Callable

from .common import canonical_json as _canonical_json


BFCL_DEFAULT_SYSTEM_PROMPT = """You are an expert in composing functions. You are given a question and a set of possible functions. Based on the question, you will need to make one or more function/tool calls to achieve the purpose.
If none of the functions can be used, point it out. If the given question lacks the parameters required by the function, also point it out.
You should only return the function calls in your response.

If you decide to invoke any of the function(s), you MUST put it in the format of [func_name1(params_name1=params_value1, params_name2=params_value2...), func_name2(params)]
You SHOULD NOT include any other text in the response.

At each turn, you should try your best to complete the tasks requested by the user within the current turn. Continue to output functions to call until you have fulfilled the user's request to the best of your ability. Once you have no more functions to call, the system will consider the current turn complete and proceed to the next turn or task.

Here is a list of functions in JSON format that you can invoke.
{functions}

"""


NATIVE_ADAPTERS = {
    "native_toolace2",
    "bfcl_llama_prompt",
    "native_functionary",
    "bfcl_granite3_fc",
    "native_mistral_fc",
}


def _call_id(name: str, arguments: dict[str, Any]) -> str:
    payload = _canonical_json({"name": name, "arguments": arguments})
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:9]


def _openai_tools(functions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{"type": "function", "function": deepcopy(function)} for function in functions]


def _call_from_message(message: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    calls = message.get("tool_calls") or []
    if len(calls) != 1:
        raise ValueError("Pair history requires one call per assistant message")
    function = calls[0].get("function", calls[0])
    name = function.get("name")
    arguments = function.get("arguments", {})
    if isinstance(arguments, str):
        arguments = json.loads(arguments)
    if not isinstance(name, str) or not isinstance(arguments, dict):
        raise ValueError("Malformed assistant tool call")
    return name, arguments


def _python_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f"{_python_name(node.value)}.{node.attr}"
    raise ValueError("Function name must be a dotted identifier")


def _literal(node: ast.AST) -> Any:
    return ast.literal_eval(node)


def _parse_python_calls(text: str) -> list[dict[str, Any]]:
    stripped = text.strip().replace("```python", "").replace("```", "").strip()
    if not stripped:
        return []
    candidates: list[ast.AST]
    try:
        parsed = ast.parse(stripped, mode="eval").body
        candidates = list(parsed.elts) if isinstance(parsed, (ast.List, ast.Tuple)) else [parsed]
    except SyntaxError:
        module = ast.parse(stripped, mode="exec")
        candidates = [row.value for row in module.body if isinstance(row, ast.Expr)]
    calls: list[dict[str, Any]] = []
    for node in candidates:
        if not isinstance(node, ast.Call) or node.args:
            raise ValueError("Only keyword-only function calls are accepted")
        arguments = {item.arg: _literal(item.value) for item in node.keywords if item.arg}
        if len(arguments) != len(node.keywords):
            raise ValueError("Dictionary unpacking is not accepted")
        calls.append({"name": _python_name(node.func), "arguments": arguments})
    return calls


def _parse_json_calls(text: str, argument_key: str = "arguments") -> list[dict[str, Any]]:
    stripped = text.strip().replace("```json", "").replace("```", "").strip()
    stripped = re.sub(r"(?:<\|eot_id\|>|<\|eom_id\|>|<\|end\|>|</s>)\s*$", "", stripped)
    value = json.loads(stripped)
    values = value if isinstance(value, list) else [value]
    calls: list[dict[str, Any]] = []
    for item in values:
        if not isinstance(item, dict):
            raise TypeError("Tool call must be an object")
        name = item.get("name")
        arguments = item.get(argument_key)
        if isinstance(arguments, str):
            arguments = json.loads(arguments)
        if not isinstance(name, str) or not isinstance(arguments, dict):
            raise TypeError("Tool call needs a string name and object arguments")
        calls.append({"name": name, "arguments": arguments})
    return calls


_TRAILING_SPECIAL_TOKENS = re.compile(
    r"(?:\s*(?:<\|eot_id\|>|<\|eom_id\|>|<\|end\|>|<\|end_of_text\|>|</s>|<\|im_end\|>))+\s*$"
)


def _strip_trailing_special_tokens(text: str) -> str:
    """Remove the run of end-of-turn / end-of-text / pad tokens at the tail.

    Batched greedy generation right-pads finished rows with ``pad_token`` (set to
    ``eos_token`` by the runtime).  These adapters decode with
    ``skip_special_tokens=False`` so parsers can see native tags, which leaves a
    repeated tail such as ``<|eot_id|><|eot_id|>...`` after the real output.  The
    tail carries no model content; stripping it is a decode correction only.
    """
    return _TRAILING_SPECIAL_TOKENS.sub("", text)


def _parse_json_object_sequence(text: str, argument_key: str) -> list[dict[str, Any]]:
    """Parse one or more JSON tool-call objects written back to back.

    Accepts a single object, a JSON list of objects, or several objects separated
    by ``;`` / ``,`` / whitespace (ToolACE-2's native multi-call rendering).
    """
    stripped = text.strip().replace("```json", "").replace("```", "").strip()
    decoder = json.JSONDecoder()
    position = 0
    values: list[Any] = []
    while position < len(stripped):
        while position < len(stripped) and stripped[position] in " \t\r\n;,":
            position += 1
        if position >= len(stripped):
            break
        value, end = decoder.raw_decode(stripped, position)
        values.extend(value if isinstance(value, list) else [value])
        position = end
    calls: list[dict[str, Any]] = []
    for item in values:
        if not isinstance(item, dict):
            raise TypeError("Tool call must be an object")
        name = item.get("name")
        arguments = item.get(argument_key)
        if isinstance(arguments, str):
            arguments = json.loads(arguments)
        if not isinstance(name, str) or not isinstance(arguments, dict):
            raise TypeError("Tool call needs a string name and object arguments")
        calls.append({"name": name, "arguments": arguments})
    return calls


def _parse_tagged_json(text: str, pattern: str) -> list[dict[str, Any]]:
    matches = re.findall(pattern, text.strip(), re.DOTALL)
    if not matches:
        return []
    calls: list[dict[str, Any]] = []
    for match in matches:
        payload = match.strip()
        if not payload.startswith("["):
            payload = f"[{payload}]"
        calls.extend(_parse_json_calls(payload))
    return calls


def decode_native_tool_calls(text: str, adapter: str) -> dict[str, Any]:
    text = _strip_trailing_special_tokens(text)
    try:
        if adapter == "bfcl_llama_prompt":
            calls = _parse_python_calls(text)
        elif adapter == "native_toolace2":
            calls = _parse_json_object_sequence(
                text.replace("<|python_tag|>", ""), "parameters"
            )
        elif adapter == "native_functionary":
            matches = re.findall(r"<function=([^>]+)>(.*?)</function>", text, re.DOTALL)
            calls = []
            for name, payload in matches:
                arguments = json.loads(payload)
                if not isinstance(arguments, dict):
                    raise TypeError("Functionary arguments must be an object")
                calls.append({"name": name.strip(), "arguments": arguments})
        elif adapter == "bfcl_granite3_fc":
            calls = _parse_tagged_json(
                text.lstrip("ASSISTANT:"),
                r"(?:<tool_call>|<\|tool_call\|>)(.*?)(?:</tool_call>|<\|/tool_call\|>|$)",
            )
        elif adapter == "native_mistral_fc":
            payload = text.strip()
            if payload.startswith("[TOOL_CALLS]"):
                payload = payload[len("[TOOL_CALLS]") :]
            calls = _parse_json_calls(payload)
        else:
            raise ValueError(f"Unknown adapter: {adapter}")
        if not calls:
            return {"format_valid": False, "calls": [], "error": "no tool calls"}
        return {"format_valid": True, "calls": calls, "error": None}
    except Exception as exc:
        return {"format_valid": False, "calls": [], "error": repr(exc)}


def _messages_with_ids(
    messages: list[dict[str, Any]], *, argument_strings: bool
) -> list[dict[str, Any]]:
    rendered: list[dict[str, Any]] = []
    last_id: str | None = None
    for message in deepcopy(messages):
        if message.get("tool_calls"):
            name, arguments = _call_from_message(message)
            last_id = _call_id(name, arguments)
            rendered.append(
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": last_id,
                            "type": "function",
                            "function": {
                                "name": name,
                                "arguments": _canonical_json(arguments)
                                if argument_strings
                                else arguments,
                            },
                        }
                    ],
                }
            )
        elif message["role"] == "tool":
            if last_id is None:
                raise ValueError("Tool result without a preceding assistant call")
            rendered.append(
                {
                    "role": "tool",
                    "name": message.get("name"),
                    "tool_call_id": last_id,
                    "content": str(message.get("content", "")),
                }
            )
        else:
            rendered.append(message)
    return rendered


def _messages_as_content(
    messages: list[dict[str, Any]],
    call_formatter: Callable[[str, dict[str, Any]], str],
    tool_role: str,
) -> list[dict[str, Any]]:
    rendered: list[dict[str, Any]] = []
    for message in deepcopy(messages):
        if message.get("tool_calls"):
            name, arguments = _call_from_message(message)
            rendered.append(
                {"role": "assistant", "content": call_formatter(name, arguments)}
            )
        elif message["role"] == "tool":
            rendered.append({"role": tool_role, "content": str(message.get("content", ""))})
        else:
            rendered.append({"role": message["role"], "content": str(message.get("content", ""))})
    return rendered


def _render_watt(messages: list[dict[str, Any]], functions: list[dict[str, Any]]) -> str:
    system = BFCL_DEFAULT_SYSTEM_PROMPT.format(functions=json.dumps(functions))
    rows = _messages_as_content(
        messages,
        lambda name, args: f"[{name}({','.join(f'{key}={value!r}' for key, value in args.items())})]",
        "ipython",
    )
    rows.insert(0, {"role": "system", "content": system})
    prompt = "<|begin_of_text|>"
    for row in rows:
        prompt += (
            f"<|start_header_id|>{row['role']}<|end_header_id|>\n\n"
            f"{row['content'].strip()}<|eot_id|>"
        )
    return prompt + "<|start_header_id|>assistant<|end_header_id|>\n\n"


def _render_granite(messages: list[dict[str, Any]], functions: list[dict[str, Any]]) -> str:
    rows = _messages_as_content(
        messages,
        lambda name, args: "<|tool_call|>" + json.dumps(
            [{"name": name, "arguments": args}], ensure_ascii=False
        ),
        "tool",
    )
    system = (
        "Knowledge Cutoff Date: April 2024.\nToday's Date: April 29, 2025.\n"
        "You are Granite, developed by IBM. You are a helpful AI assistant with access "
        "to the following tools. When a tool is required to answer the user's query, "
        "respond with <|tool_call|> followed by a JSON list of tools used. If a tool "
        "does not exist in the provided list of tools, notify the user that you do not "
        "have the ability to fulfill the request."
    )
    prompt = f"<|start_of_role|>system<|end_of_role|>{system}<|end_of_text|>\n"
    prompt += (
        "<|start_of_role|>tools<|end_of_role|>"
        + json.dumps(functions, ensure_ascii=False, indent=4)
        + "<|end_of_text|>\n"
    )
    for row in rows:
        prompt += (
            f"<|start_of_role|>{row['role']}<|end_of_role|>"
            f"{row['content']}<|end_of_text|>\n"
        )
    return prompt + "<|start_of_role|>assistant<|end_of_role|>"


def render_native_prompt(
    adapter: str,
    tokenizer: Any,
    messages: list[dict[str, Any]],
    functions: list[dict[str, Any]],
) -> str:
    if adapter not in NATIVE_ADAPTERS:
        raise ValueError(f"Unknown adapter: {adapter}")
    if adapter == "bfcl_llama_prompt":
        return _render_watt(messages, functions)
    if adapter == "bfcl_granite3_fc":
        return _render_granite(messages, functions)
    if adapter == "native_functionary":
        rows = _messages_with_ids(messages, argument_strings=True)
        return tokenizer.apply_chat_template(
            rows, tools=_openai_tools(functions), tokenize=False, add_generation_prompt=True
        )
    if adapter == "native_mistral_fc":
        rows = _messages_with_ids(messages, argument_strings=False)
        return tokenizer.apply_chat_template(
            rows, tools=_openai_tools(functions), tokenize=False, add_generation_prompt=True
        )
    if adapter == "native_toolace2":
        rows = _messages_with_ids(messages, argument_strings=False)
        return tokenizer.apply_chat_template(
            rows, tools=_openai_tools(functions), tokenize=False, add_generation_prompt=True
        )
    raise AssertionError("unreachable")
