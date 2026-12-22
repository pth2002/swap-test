"""Recompute every table, Figure 4 and the numbers in the text from the released trajectories.

    python reproduce.py             print all tables, write results/, and compare with the printed numbers
    python reproduce.py --table 3   one table

Needs numpy, scipy and matplotlib. No model, no GPU and no network access. The run takes under a minute.
A value agrees with the paper when the printed number is a rounding of the recomputed one.
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any, Callable

from swaptest import analysis as A
from swaptest.common import read_json, resolve

Value = float | int | None
Table = tuple[str, list[str], dict[str, list[Any]]]
LARGE = {"qwen3_32b": "Qwen3-32B", **A.API}


class Pct(float):
    """A share between 0 and 1 that is printed in percent."""

    digits = 1


class Pct0(Pct):
    digits = 0


def shown(x: Any) -> str:
    if x is None:
        return "n/a"
    if isinstance(x, tuple):  # (template, values)
        return x[0].format(*(shown(v) for v in x[1]))
    if isinstance(x, Pct):
        return str(Decimal(str(round(100 * float(x), 9))).quantize(Decimal(1).scaleb(-x.digits), ROUND_HALF_UP))
    return str(x)


def flat(cells: list[Any]) -> list[Value]:
    out: list[Value] = []
    for c in cells:
        if isinstance(c, tuple):
            out += flat(c[1])
        else:
            out.append(100 * float(c) if isinstance(c, Pct) else c)
    return out


def ci(value: float, bounds: tuple[float, float]) -> tuple:
    return "{} [{}, {}]", [Pct(value), Pct(bounds[0]), Pct(bounds[1])]


# ------------------------------------------------------------------ tables
def table_1() -> Table:
    names = {**A.EIGHT, "hammer21_7b_full_precision": "Hammer, full-precision weights", "hammer21_7b_native_history": "Hammer, native history format",
             "xlam2_8b_full_precision": "xLAM, full-precision weights", "claude_sonnet_5_5_high_effort": "Claude Sonnet 5.5, high reasoning effort",
             "qwen3_32b": "Qwen3-32B", **{k: f"{v} (API)" for k, v in A.API.items()}}
    rows = {}
    for key, name in names.items():
        s = A.swap_summary(key)
        rows[name] = [Pct(s["uv"]), Pct(s["vu"]), Pct(s["R"]), s["flips"], ci(s["F"], s["ci"]), ("{}/{}", [s["worse"], s["better"]]),
                      ("{} of {}", s["diverged"]), ("{} of {}", s["agreed"]), s["rerun"]]
    return "Turn outcomes after both orders of 233 certified multi-turn pairs", ["model", "success h_uv", "success h_vu", "R", "flips", "flip rate [95% interval]", "worse/better", "first decision diverged", "agreed", "rerun flips"], rows


def table_2() -> Table:
    columns = [*A.ENVIRONMENTS, *A.STEPS.values()]
    rows = {k: [c[x] for x in columns] for k, c in A.composition().items()}
    for key, name in {**A.EIGHT, "qwen3_32b": "Qwen3-32B"}.items():
        c = A.flips_by_cell(key)
        rows[name] = [c[x] for x in columns]
    return "Composition of the 233 pairs, and flips by environment and following step", ["", *columns], rows


def table_3() -> Table:
    units = {"Qwen3-32B": ("multi_turn_sampling", "qwen3_32b"), "Hammer2.1-7B": ("multi_turn_sampling", "hammer21_7b"), "xLAM-2-8B": ("multi_turn_sampling", "xlam2_8b"),
             **{A.API[m]: ("multi_turn_api_repeat", m) for m in ("deepseek_v4_flash", "claude_sonnet_5_5", "gpt_6_1_sol")}}
    values = {**{name: A.repeated(*unit) for name, unit in units.items()}, "three API models": A.pooled_api()}
    return "Repeated rollouts from both orders of the 233 pairs", ["model", "mean success", "R", "F", "W", "X [95% interval]"], {name: [*(Pct(s[k]) for k in "SRFW"), ci(s["X"], s["ci"])] for name, s in values.items()}


def table_4() -> Table:
    models = {"hammer21_7b": "Hammer2.1-7B", "xlam2_8b": "xLAM-2-8B", "qwen3_4b": "Qwen3-4B"}
    s = {m: A.single_summary(m) for m in models}
    rows = {k: [ci(*s[m][k]) for m in models] for k in ("divergence", "harmless")}
    rows["wording"] = [Pct(s[m]["wording"]) for m in models]
    rows["harmful"] = [ci(*s[m]["harmful"]) for m in models]
    rows["next-decision failure, h_uv"] = [Pct(s[m]["fail_uv"]) for m in models]
    rows["next-decision failure, h_vu"] = [Pct(s[m]["fail_vu"]) for m in models]
    rows["h_vu minus h_uv"] = [ci(*s[m]["difference"]) for m in models]
    return "Swap test on 694 certified single-turn pairs", ["", *models.values()], rows


def table_5() -> Table:
    names = {"hammer21_7b": "Hammer2.1-7B", "xlam2_8b": "xLAM-2-8B", "qwen3_4b": "Qwen3-4B", "functionary_small_v31": "Functionary-v3.1", "watt_tool_8b": "watt-tool-8B",
             "toolace2_8b": "ToolACE-2-8B", "ministral_8b_2410": "Ministral-8B", **LARGE}
    rows = {}
    for key, name in names.items():
        s = A.orders(key)
        again = A.orders(f"{key}_reruns") if key in A.API else None
        cell = lambda k: ("{}/{}", [Pct(s[k]), Pct(again[k])]) if again else Pct(s[k])  # noqa: B023, E731
        rows[name] = [cell("identical"), cell("dependent"), Pct(s["fail_dataset"]), cell("fail_worst"), ("{} / {} / {}", [Pct0(s["by_distance"][d]) for d in (1, 2, 3)]), Pct(s["found"])]
    return "All six orders of three pairwise-certified calls", ["model", "all six identical", "order-dependent", "failure dataset order", "failure worst order", "divergence at 1 / 2 / 3 pairs", "found by two swaps"], rows


def table_6() -> Table:
    rows = {}
    keys = ("parallel", "eligible", "flips", "rerun")
    order = ["hammer21_7b", "granite31_8b", "qwen3_8b", "xlam2_8b", "watt_tool_8b", "qwen3_4b", "toolace2_8b", "functionary_small_v31"]
    line = lambda m: [Pct(A.own_calls(m)["success"]), *(A.own_calls(m)[k] for k in keys)]  # noqa: E731
    for m in order:
        rows[A.EIGHT[m]] = line(m)
    rows["all eight"] = [sum(A.own_calls(m)[k] for m in order) for k in keys]
    for m, name in LARGE.items():
        rows[name] = line(m)
    return "The models' own parallel calls logged in both orders, 742 turns per model", ["model", "turn success", "parallel turns", "eligible turns", "flips", "rerun flips"], rows


def table_7() -> Table:
    rows = {}
    for m, name in {"hammer21_7b": "Hammer2.1-7B", "qwen3_32b": "Qwen3-32B", "xlam2_8b": "xLAM-2-8B"}.items():
        s = A.alarms(m)
        rows[name] = [Pct(s[signal][k]) for k in ("alarms", "precision", "recall") for signal in ("retry", "swap")]
    return "Retry and swap as signals for a failing rollout", ["model", "alarms retry", "alarms swap", "precision retry", "precision swap", "recall retry", "recall swap"], rows


TABLES: dict[str, Callable[[], Table]] = {f"table_{i}": f for i, f in enumerate((table_1, table_2, table_3, table_4, table_5, table_6, table_7), 1)}


# ------------------------------------------------------------------ numbers in the text
def text_numbers() -> dict[str, list[Value]]:
    eight, api = list(A.EIGHT), list(A.API)
    T = {m: A.swap_summary(m) for m in (*eight, *LARGE, "claude_sonnet_5_5_high_effort", "hammer21_7b_full_precision", "hammer21_7b_native_history", "xlam2_8b_full_precision")}
    H, Q32 = T["hammer21_7b"], T["qwen3_32b"]
    adjacent = read_json("data/multi_turn_adjacent_pairs.json")
    labels = Counter(p["label"] for p in adjacent)
    items = A.swap_items("hammer21_7b")
    per_task = Counter(i["task_id"] for i in items)
    comp = A.composition()["pairs"]
    audit, harmful_audit = read_json("data/audits/certification_audit.json")["records"], read_json("data/audits/harmful_divergence_audit.json")["records"]
    lengths = [read_json(f"data/audits/prompt_lengths_{k}_turn.json")["models"].values() for k in ("single", "multi")]
    equal = [min(sum(r["uv_tokens"] == r["vu_tokens"] for r in m["rows"]) for m in models) for models in lengths]
    ratios = [T[m]["F_over_E"] for m in ("qwen3_8b", "toolace2_8b", "qwen3_4b", "hammer21_7b", "watt_tool_8b", "functionary_small_v31")]
    gaps = [100 * (T[m]["uv"] - T[m]["R"]) for m in ("qwen3_8b", "toolace2_8b", "qwen3_4b", "functionary_small_v31")]
    rep = {m: A.repeated("multi_turn_sampling", m) for m in ("hammer21_7b", "xlam2_8b", "qwen3_32b")}
    api_rep = {m: A.repeated("multi_turn_api_repeat", m) for m in api}
    pooled = A.pooled_api()
    success = [100 * T[m][k] for m in api for k in ("uv", "vu")]
    low, high = A.reasoning("claude_sonnet_5_5"), A.reasoning("claude_sonnet_5_5_high_effort")
    split = {k: [sum(T[m][k][j] for m in eight) for j in (0, 1)] for k in ("diverged", "agreed")}
    by_step = {m: {s: [sum(i["flip"] for i in A.swap_items(m) if A.STEPS[i["stratum"]] == s), comp[s]] for s in A.STEPS.values()} for m in ("hammer21_7b", "granite31_8b")}
    three = ("hammer21_7b", "xlam2_8b", "qwen3_4b")
    five = ("toolace2_8b", "watt_tool_8b", "functionary_small_v31", "granite31_8b", "ministral_8b_2410")
    acc = {m: [100 * x for x in A.unswapped_accuracy(m)] for m in (*three, *five)}
    S = {m: A.single_summary(m) for m in three}
    sampled = {m: [100 * x for x in A.sampled_single_turn(m)] for m in three}
    forms = {m: A.forms(m) for m in (*three, *five)}
    others = [100 * f["call_selection_rate"] for m, f in forms.items() if f["call_pairs"] and m != "hammer21_7b"]
    single = A.decisions("hammer21_7b")
    seven = ("hammer21_7b", "xlam2_8b", "qwen3_4b", "functionary_small_v31", "watt_tool_8b", "toolace2_8b", "ministral_8b_2410")
    O = {m: A.orders(m) for m in (*seven, "qwen3_32b", *api, *(f"{m}_reruns" for m in api))}  # noqa: E741
    worst = {m: 100 * (O[m]["fail_worst"] - O[m]["fail_dataset"]) for m in (*seven, "qwen3_32b")}
    pos = {m: 100 * (c["last two swapped"] - c["first two swapped"]) for m, c in ((m, A.position_contrast(m)) for m in (*seven, "qwen3_32b"))}
    earlier, later = A.repeated_calls()
    N = {m: A.own_calls(m) for m in (*eight, *LARGE)}
    own = lambda k, models: sum(N[m][k] for m in models)  # noqa: E731
    share = lambda models: [100 * N[m]["eligible"] / N[m]["turns"] for m in models]  # noqa: E731
    sig = {m: A.failure_signals(m) for m in three}
    conf = {m: A.confident_order(m) for m in three}
    alarm = A.alarms("qwen3_32b")
    pct = lambda k: 100 * k[0] / k[1]  # noqa: E731
    return {
        "intro_flips": [min(100 * T[m]["F"] for m in eight), max(100 * T[m]["F"] for m in eight), H["pairs"]],
        "intro_rerun": [max(T[m]["rerun"] for m in eight)],
        "intro_hammer": [H["flips"], 100 * H["uv"]], "intro_hammer_r": [100 * H["R"]], "intro_worst": [max(worst.values())],
        "certification_audit": [len(audit), sum(r["commute"] and r["no_dataflow"] and r["no_write_conflict"] for r in audit)],
        "prompt_lengths": equal, "harmful_audit": [sum(r["harmful"] for r in harmful_audit), len(harmful_audit)],
        "adjacent_pairs": [len(A.read_jsonl("data/bfcl/BFCL_v3_multi_turn_base.json")), len(adjacent)],
        "adjacent_labels": [labels["commutable"], labels["dependent"], labels["abstained"]],
        "no_later_decision": [labels["commutable"], sum(p["label"] == "commutable" and not p["used"] for p in adjacent)],
        "rollout_pairs": [sum(p["used"] for p in adjacent), len(per_task), min(per_task.values()), max(per_task.values())],
        "steps": [comp["same turn"], comp["next user message"]],
        "open_flips": [min(T[m]["flips"] for m in eight), max(T[m]["flips"] for m in eight), H["pairs"], max(T[m]["rerun"] for m in eight)],
        "full_precision": [T["hammer21_7b_full_precision"]["flips"], T["xlam2_8b_full_precision"]["flips"], H["flips"], T["xlam2_8b"]["flips"]],
        "native_history": [T["hammer21_7b_native_history"]["flips"]],
        "hammer_success": [100 * H["uv"], H["worse"], H["better"]], "hammer_r_gap": [100 * H["R"], 100 * (H["uv"] - H["R"])], "r_gaps": [min(gaps), max(gaps)],
        "qwen4b_swap": [100 * (T["qwen3_4b"]["uv"] - T["qwen3_4b"]["vu"]), T["qwen3_4b"]["worse"], T["qwen3_4b"]["flips"]],
        "ratio_range": [T["xlam2_8b"]["F_over_E"], min(ratios), max(ratios), T["granite31_8b"]["F_over_E"]],
        "ratio_pairs": [100 * T["qwen3_8b"]["uv"], T["qwen3_8b"]["F_over_E"], T["functionary_small_v31"]["F_over_E"]],
        "qwen32b_flips": [Q32["flips"], Q32["rerun"]], "qwen32b_sides": [Q32["worse"], Q32["better"]], "qwen32b_success": [100 * Q32[k] for k in ("uv", "vu", "R")], "qwen32b_ratio": [Q32["F_over_E"]],
        "sampling_within": [100 * rep["hammer21_7b"]["W"]], "sampling_excess": [100 * rep["qwen3_32b"]["X"], 100 * rep["hammer21_7b"]["X"]],
        "sampling_xlam": [100 * rep["xlam2_8b"]["X"], T["xlam2_8b"]["flips"]],
        "api_success": [min(success), max(success)], "api_rerun": [min(T[m]["rerun"] for m in api), max(T[m]["rerun"] for m in api)],
        "api_flips": [T[m][k] for m in api for k in ("flips", "rerun")], "api_excess": [pooled["pairs"], 100 * pooled["X"]],
        "api_excess_each": [100 * api_rep[m]["X"] for m in ("deepseek_v4_flash", "claude_sonnet_5_5", "gpt_6_1_sol")],
        "reasoning": [100 * high[0], 100 * low[0], high[1], low[1]],
        "high_effort": [T["claude_sonnet_5_5_high_effort"]["flips"], T["claude_sonnet_5_5_high_effort"]["rerun"]],
        "first_decision_count": [split["diverged"][0], split["diverged"][0] + split["agreed"][0]], "first_decision_rate": [pct(split["diverged"]), pct(split["agreed"])],
        "first_decision_32b": [Q32["diverged"][0], Q32["flips"]],
        "vehicle": [comp["vehicle control"], H["pairs"], A.flips_by_cell("hammer21_7b")["vehicle control"], H["flips"]],
        "hammer_steps": [pct(by_step["hammer21_7b"][s]) for s in A.STEPS.values()], "granite_steps": [by_step["granite31_8b"]["next user message"][0]],
        "single_pairs": [len(single), len({r["task_id"] for r in single})],
        "gate_three": [f(acc[m][j] for m in three) for j in (0, 1) for f in (min, max)], "gate_five": [f(acc[m][j] for m in five) for j in (0, 1) for f in (min, max)],
        "harmful_rates": [100 * S[m]["harmful"][0] for m in ("hammer21_7b", "xlam2_8b")], "hammer_stop": [forms["hammer21_7b"]["continue_or_stop"], forms["hammer21_7b"]["harmful"]],
        "failure_change": [-100 * S[m]["difference"][0] for m in three], "sampled_decisions": [sampled[m][j] for j in (0, 1) for m in three],
        "harmful_spread": [100 * forms[m]["harmful_rate"] for m in ("watt_tool_8b", "granite31_8b")],
        "call_selection": [min(others), max(others), len(others) + 1, 100 * forms["hammer21_7b"]["call_selection_rate"]],
        "continue_or_stop": [forms[m][k] for m in ("toolace2_8b", "hammer21_7b") for k in ("continue_or_stop", "harmful")],
        "error_gap": [f(100 * x["error_gap"] for x in forms.values()) for f in (min, max)],
        "triples": [O["hammer21_7b"]["triples"], O["hammer21_7b"]["tasks"]], "identical_range": [f(100 * O[m]["identical"] for m in seven) for f in (min, max)],
        "worst_gap": [min(worst[m] for m in seven), max(worst[m] for m in seven), *(100 * O[m][k] for m in ("hammer21_7b", "xlam2_8b") for k in ("fail_worst", "fail_dataset"))],
        "one_random_swap": [f(100 * O[m]["found_by_one"] for m in (*seven, "qwen3_32b")) for f in (min, max)],
        "qwen32b_orders": [100 * O["qwen3_32b"]["dependent"], worst["qwen3_32b"]], "deepseek_reruns": [100 * O["deepseek_v4_flash_reruns"]["identical"]],
        "deepseek_orders": [100 * O["deepseek_v4_flash"]["dependent"], 100 * O["deepseek_v4_flash_reruns"]["dependent"], 100 * (O["deepseek_v4_flash"]["fail_worst"] - O["deepseek_v4_flash_reruns"]["fail_worst"])],
        "position_mean": [A.mean(pos.values())],
        "position_models": [pos["toolace2_8b"], pos["hammer21_7b"], pos["ministral_8b_2410"], max(abs(v) for m, v in pos.items() if m not in ("toolace2_8b", "hammer21_7b", "ministral_8b_2410"))],
        "repeated_calls": [earlier, earlier + later], "turns": [N["hammer21_7b"]["turns"]],
        "own_flips": [own("eligible", eight), own("flips", eight), own("rerun", eight)], "own_flips_models": [N["functionary_small_v31"]["flips"], N["hammer21_7b"]["flips"]],
        "eligible_share": [min(share(eight)), max(share(eight))], "flip_share": [own("flips", eight), 100 * own("flips", eight) / own("turns", eight)],
        "api_eligible": [min(share(api)), max(share(api)), N["claude_sonnet_5_5"]["eligible"], N["claude_sonnet_5_5"]["turns"]],
        "qwen32b_own": [N["qwen3_32b"][k] for k in ("flips", "eligible", "rerun")], "claude_own": [N["claude_sonnet_5_5"][k] for k in ("flips", "rerun")], "api_own": [own("flips", api), own("rerun", api)],
        "flip_rate_split": [pct(split["diverged"]), pct(split["agreed"])],
        "failure_split": [100 * sig[m][k] for m in ("xlam2_8b", "qwen3_4b") for k in ("failure_if_diverged", "failure_if_agreed")],
        "auroc": [min(sig[m]["auroc_divergence"] for m in ("xlam2_8b", "qwen3_4b")), sig["xlam2_8b"]["auroc_confidence"], sig["qwen3_4b"]["auroc_confidence"]],
        "stop_rule": [sig["hammer21_7b"]["auroc_stop"], sig["hammer21_7b"]["auroc_divergence"], 100 * sig["hammer21_7b"]["recall_divergence_or_stop"]],
        "greedy_reruns": [sum(T[m]["rerun"] for m in eight), sum(T[m]["flips"] for m in eight)],
        "retry_recall": [100 * alarm[s]["recall"] for s in ("swap", "retry")], "retry_precision": [100 * alarm[s]["precision"] for s in ("retry", "swap")],
        "confidence": [100 * conf[m]["right"] for m in ("xlam2_8b", "hammer21_7b")], "early_stop": [conf["hammer21_7b"]["early_stop"], conf["hammer21_7b"]["pairs"]],
        "confident_stop": [conf["hammer21_7b"]["confident_stop"], conf["hammer21_7b"]["early_stop"]],
        "ranking": [A.rank_stability()],
    }


# ------------------------------------------------------------------ Figure 4
def figure_4(path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    models = {"hammer21_7b": "Hammer", "xlam2_8b": "xLAM-2", "qwen3_4b": "Qwen3-4B", "functionary_small_v31": "Functionary", "watt_tool_8b": "watt-tool", "toolace2_8b": "ToolACE-2",
              "ministral_8b_2410": "Ministral", "granite31_8b": "Granite-3.1"}
    forms = [A.forms(m) for m in models]
    x = list(range(len(models)))
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.6, 2.3), gridspec_kw={"width_ratios": [1.15, 1]})
    bottom = [0.0] * len(x)
    for key, label, color in (("tool_calls", "tool call", "#55A868"), ("answer", "text answer", "#4C72B0"), ("malformed", "malformed", "#C44E52")):
        values = [100 * f["types"][key] for f in forms]
        left.bar(x, values, bottom=bottom, color=color, label=label, width=0.7)
        bottom = [b + v for b, v in zip(bottom, values)]
    left.set_xticks(x)
    left.set_xticklabels(models.values(), rotation=35, ha="right", fontsize=6.5)
    left.set_ylabel("next decision after $h_{uv}$ (%)")
    left.set_ylim(0, 135)
    left.set_yticks([0, 25, 50, 75, 100])
    left.legend(frameon=False, fontsize=6.5, loc="upper center", ncol=3)
    left.set_title("(a) decision types", fontsize=8, loc="left")
    w = 0.36
    right.bar([i - w / 2 for i in x], [100 * f["harmful_rate"] for f in forms], width=w, color="#BBBBBB", label="all pairs")
    right.bar([i + w / 2 for i in x], [100 * f["call_selection_rate"] if f["call_pairs"] else float("nan") for f in forms], width=w, color="#8172B2", label="pairs with a call from both orders")
    right.set_xticks(x)
    right.set_xticklabels([f"{n} ({f['call_pairs']})" for n, f in zip(models.values(), forms)], rotation=35, ha="right", fontsize=6.5)
    right.set_ylabel("harmful divergence (%)")
    right.legend(frameon=False, fontsize=6.5, loc="upper left")
    right.set_title("(b) harmful divergence", fontsize=8, loc="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ------------------------------------------------------------------ comparison with the paper
def agrees(value: Value, printed: str) -> bool:
    if value is None or printed == "n/a":
        return value is None and printed == "n/a"
    digits = len(printed.partition(".")[2])
    return abs(float(value) - float(printed)) <= 0.5 * 10**-digits + 1e-9


def compare(where: str, values: list[Value], printed: list[str]) -> list[str]:
    if len(values) != len(printed):
        return [f"{where}: {len(values)} recomputed values, {len(printed)} printed numbers"]
    return [f"{where}: recomputed {v}, printed {p}" for v, p in zip(values, printed) if not agrees(v, p)]


def markdown(number: str, table: Table) -> str:
    title, header, rows = table
    lines = [f"## Table {number}. {title}", "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for name, cells in rows.items():
        pad = [""] * (len(header) - 1 - len(cells))
        lines.append("| " + " | ".join([name, *pad, *map(shown, cells)]) + " |")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--table", type=int, choices=range(1, 8), default=None, help="only this table")
    parser.add_argument("--output", type=Path, default=Path("results"), help="output folder; a relative path starts at the repository root")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    printed = read_json("paper/printed_numbers.json")
    problems, count, pages = [], 0, []
    for key, build in TABLES.items():
        if args.table and key != f"table_{args.table}":
            continue
        table = build()
        pages.append(markdown(key[-1], table))
        print(pages[-1])
        if table[2].keys() != printed["tables"][key].keys():
            problems.append(f"{key}: rows differ, {sorted(table[2].keys() ^ printed['tables'][key].keys())}")
        for name, cells in table[2].items():
            numbers = printed["tables"][key].get(name, [])
            count += len(numbers)
            problems += compare(f"{key}, {name}", flat(cells), numbers)
    if args.table is None:
        values = text_numbers()
        lines = ["## Numbers in the text", "", "| section | sentence | recomputed |", "|---|---|---|"]
        if values.keys() != printed["text"].keys():
            problems.append(f"text: items differ, {sorted(values.keys() ^ printed['text'].keys())}")
        for key, item in printed["text"].items():
            count += len(item["printed"])
            problems += compare(f"text, {key}", values.get(key, []), item["printed"])
            lines.append(f"| {item['section']} | {item['sentence']} | {', '.join(str(v) if isinstance(v, int) else f'{v:.3f}' for v in values.get(key, []))} |")
        pages.append("\n".join(lines) + "\n")
        output = resolve(args.output)
        output.mkdir(parents=True, exist_ok=True)
        (output / "tables.md").write_text("\n".join(pages), encoding="utf-8", newline="\n")
        figure_4(output / "figure_4.pdf")
        print(f"written: {args.output / 'tables.md'}, {args.output / 'figure_4.pdf'}")
    for problem in problems:
        print("MISMATCH", problem)
    print(f"{count - len(problems)} of {count} printed numbers agree" if problems else f"all {count} printed numbers agree")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
