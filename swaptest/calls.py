"""Parsing of BFCL reference calls and construction of multi-turn message histories."""
from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any


MULTI_TURN_DOC_FILES = {
    "GorillaFileSystem": "gorilla_file_system.json",
    "MathAPI": "math_api.json",
    "MessageAPI": "message_api.json",
    "TwitterAPI": "posting_api.json",
    "TicketAPI": "ticket_api.json",
    "TradingBot": "trading_bot.json",
    "TravelAPI": "travel_booking.json",
    "VehicleControlAPI": "vehicle_control.json",
}


def _call_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f"{_call_name(node.value)}.{node.attr}"
    raise ValueError(f"Unsupported function expression: {ast.dump(node)}")


def parse_call_expression(
    call: str, functions: list[dict[str, Any]]
) -> dict[str, Any]:
    expression = ast.parse(call, mode="eval").body
    if not isinstance(expression, ast.Call):
        raise ValueError(f"Not a call expression: {call}")
    parsed_name = _call_name(expression.func)
    function = next(
        (
            item
            for item in functions
            if item.get("name") in {parsed_name, parsed_name.rsplit(".", 1)[-1]}
        ),
        None,
    )
    if function is None:
        raise ValueError(f"Function absent from docs: {parsed_name}")
    name = str(function["name"])
    properties = list(
        function.get("parameters", {}).get("properties", {}).keys()
    )
    if len(expression.args) > len(properties):
        raise ValueError(f"Too many positional arguments for {name}")
    arguments: dict[str, Any] = {}
    for key, node in zip(properties, expression.args, strict=False):
        arguments[key] = ast.literal_eval(node)
    for keyword in expression.keywords:
        if keyword.arg is None:
            raise ValueError("**kwargs are not supported in BFCL calls")
        if keyword.arg in arguments:
            raise ValueError(f"Duplicate argument: {keyword.arg}")
        arguments[keyword.arg] = ast.literal_eval(keyword.value)
    return {"name": name, "arguments": arguments}


def load_multiturn_functions(
    involved_classes: list[str], function_doc_root: Path
) -> list[dict[str, Any]]:
    functions: list[dict[str, Any]] = []
    for class_name in involved_classes:
        if class_name not in MULTI_TURN_DOC_FILES:
            raise ValueError(f"Unknown BFCL multi-turn class: {class_name}")
        path = function_doc_root / MULTI_TURN_DOC_FILES[class_name]
        value = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if not value or not all(isinstance(item, dict) for item in value):
            raise ValueError(f"Function docs must be non-empty JSONL objects: {path}")
        functions.extend(value)
    return functions


def blueprint_to_messages(
    blueprint: list[dict[str, Any]], functions: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    call_name_by_id: dict[str, str] = {}
    for entry in blueprint:
        role = entry.get("role")
        if role == "user":
            messages.append({"role": "user", "content": str(entry["content"])})
        elif role == "assistant_tool_call":
            parsed = parse_call_expression(str(entry["call"]), functions)
            call_id = str(entry["tool_call_id"])
            call_name_by_id[call_id] = parsed["name"]
            messages.append(
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {
                                "name": parsed["name"],
                                "arguments": json.dumps(
                                    parsed["arguments"],
                                    ensure_ascii=False,
                                    sort_keys=True,
                                    separators=(",", ":"),
                                ),
                            },
                        }
                    ],
                }
            )
        elif role == "tool_result":
            call_id = str(entry["tool_call_id"])
            if call_id not in call_name_by_id:
                raise ValueError(f"Tool result has no preceding call: {call_id}")
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "name": call_name_by_id[call_id],
                    "content": str(entry["content"]),
                }
            )
        else:
            raise ValueError(f"Unsupported blueprint role: {role}")
    return messages
