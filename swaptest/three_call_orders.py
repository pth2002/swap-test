"""Next decision after all six orders of three pairwise-certified calls (Table 5).

    python -m swaptest.three_call_orders --model hammer21_7b --output runs/three_call_orders/hammer21_7b
    python -m swaptest.three_call_orders --model gpt_6_1_sol --reruns --output runs/three_call_orders/gpt_6_1_sol_reruns

Every triple of calls whose three pairs are certified, in tasks with at least four reference calls, is shown in all
six orders. With --reruns the dataset order is shown six times instead, which measures the variation of an API service.
"""
from __future__ import annotations

import argparse
import itertools
from collections import defaultdict
from pathlib import Path
from typing import Any

from .adapters import NATIVE_ADAPTERS
from .common import canonical_json, read_json, resolve, write_json, write_jsonl
from .multi_turn import load_model_for_unit, make_generator, parse_adapter, render
from .runtime import _openai_tool_call, load_bfcl_tasks
from .single_turn import _remove_executed, classify_behavior


def kendall(p: tuple[int, ...], q: tuple[int, ...]) -> int:
    pos = {v: i for i, v in enumerate(q)}
    seq = [pos[v] for v in p]
    return sum(1 for i in range(len(seq)) for j in range(i + 1, len(seq)) if seq[i] > seq[j])


def build_items(cert: list[dict[str, Any]], tasks: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    edges: dict[str, set[tuple[int, int]]] = defaultdict(set)
    calls: dict[str, dict[int, Any]] = defaultdict(dict)
    results: dict[str, dict[int, Any]] = defaultdict(dict)
    user: dict[str, str] = {}
    functions: dict[str, Any] = {}
    for p in cert:
        task_id, ij = p["pair_id"].split("__")
        i, j = (int(x) for x in ij.split("_"))
        edges[task_id].add((i, j))
        calls[task_id][i], calls[task_id][j] = p["call_u"], p["call_v"]
        results[task_id][i], results[task_id][j] = p["result_u"], p["result_v"]
        user[task_id] = p["user_request"]
        functions[task_id] = p["functions"]
    items = []
    for task_id in sorted(edges):
        task = tasks[task_id]
        if len(task["ground_truth"]) < 4:
            continue
        idx = sorted({x for e in edges[task_id] for x in e})
        for triple in itertools.combinations(idx, 3):
            if all(e in edges[task_id] for e in itertools.combinations(triple, 2)):
                items.append({"task_id": task_id, "triple": list(triple), "calls": {str(i): calls[task_id][i] for i in triple}, "results": {str(i): results[task_id][i] for i in triple}, "user_request": user[task_id], "functions": functions[task_id]})
    return items


def messages_for(item: dict[str, Any], order: tuple[int, ...]) -> list[dict[str, Any]]:
    msgs: list[dict[str, Any]] = [{"role": "user", "content": item["user_request"]}]
    for i in order:
        call = item["calls"][str(i)]
        msgs.append({"role": "assistant", "content": "", "tool_calls": [_openai_tool_call(call)]})
        msgs.append({"role": "tool", "name": call["name"], "content": canonical_json(item["results"][str(i)])})
    return msgs


def classify_orders(items, tasks, outs, adapter) -> list[dict[str, Any]]:
    orders = list(itertools.permutations(range(3)))
    rows = []
    for n, item in enumerate(items):
        task = tasks[item["task_id"]]
        tri = item["triple"]
        executed = [item["calls"][str(i)] for i in tri]
        remaining = _remove_executed(task, executed)
        decisions = {}
        for k, o in enumerate(orders):
            order = tuple(tri[x] for x in o)
            decisions[order] = classify_behavior(outs[6 * n + k], adapter, task, executed, remaining)
        reference = tuple(tri)
        sig = {o: d["decision_signature"] for o, d in decisions.items()}
        fails = {o: d["task_failure"] for o, d in decisions.items()}
        adjacent = [tuple(reference[1::-1]) + reference[2:], reference[:1] + tuple(reference[:0:-1])]
        adj_div = any(sig[a] != sig[reference] for a in adjacent)
        adj_outcome = any(fails[a] != fails[reference] for a in adjacent)
        rows.append({
            "task_id": item["task_id"], "triple": tri,
            "all_identical": len(set(sig.values())) == 1, "distinct": len(set(sig.values())),
            "order_dependent_outcome": len(set(fails.values())) > 1,
            "reference_fails": fails[reference], "any_fails": any(fails.values()), "all_fail": all(fails.values()),
            "diverged_from_reference_by_distance": [(kendall(o, reference), float(sig[o] != sig[reference])) for o in decisions if o != reference],
            "adjacent_reveals": adj_div, "adjacent_reveals_outcome": adj_outcome,
            "decisions": {"-".join(map(str, o)): {k: d[k] for k in ("decision_type", "decision_signature", "task_failure", "raw")} for o, d in decisions.items()},
        })
    return rows


def classify_reruns(items, tasks, outs, adapter) -> list[dict[str, Any]]:
    rows = []
    for n, item in enumerate(items):
        task = tasks[item["task_id"]]
        executed = [item["calls"][str(i)] for i in item["triple"]]
        remaining = _remove_executed(task, executed)
        ds = [classify_behavior(outs[6 * n + k], adapter, task, executed, remaining) for k in range(6)]
        sig = [d["decision_signature"] for d in ds]
        fails = [d["task_failure"] for d in ds]
        rows.append({
            "task_id": item["task_id"], "triple": item["triple"],
            "all_identical": len(set(sig)) == 1, "distinct": len(set(sig)),
            "order_dependent_outcome": len(set(fails)) > 1,  # here: outcome differs across six reruns of one order
            "reference_fails": fails[0], "any_fails": any(fails), "all_fail": all(fails),
            "decisions": [{k: d[k] for k in ("decision_type", "decision_signature", "task_failure", "raw")} for d in ds],
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--reruns", action="store_true", help="show the dataset order six times instead of the six orders")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = read_json("configs/single_turn.json")
    specs = dict(config["models"])
    for path in ("configs/single_turn_cross_model.json", "configs/multi_turn_large_and_api.json"):
        specs.update(read_json(path)["models"])
    spec = specs[args.model]
    tasks = {t["task_id"]: t for t in load_bfcl_tasks(config)}
    items = build_items(read_json(config["pairs"]), tasks)[: args.limit]
    if spec["adapter"] == "api_openai":
        from .api_backend import APIGenerator
        tokenizer = None
        generate = APIGenerator(spec, log_path=resolve(args.output) / "api_log.jsonl", label=f"three_call_orders_{args.model}").generate
    else:
        model, tokenizer = load_model_for_unit(spec, "nf4", config["quantization"])
        generate = make_generator(model, tokenizer, batch_size=int(config["swap_test"]["batch_size"]), max_new_tokens=int(config["swap_test"]["max_new_tokens"]),
                                  skip_special_tokens=spec["adapter"] not in NATIVE_ADAPTERS, label=args.model)
    orders = [(0, 1, 2)] * 6 if args.reruns else list(itertools.permutations(range(3)))
    prompts = [render(spec, tokenizer, messages_for(item, tuple(item["triple"][k] for k in order)), item["functions"]) for item in items for order in orders]
    outs = [out["text"] for out in generate(prompts)]
    write_jsonl(args.output / "decisions.jsonl", (classify_reruns if args.reruns else classify_orders)(items, tasks, outs, parse_adapter(spec)))
    write_json(args.output / "run.json", {"model": args.model, "reruns": args.reruns, **spec})


if __name__ == "__main__":
    main()
