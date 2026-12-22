"""Statistics behind the tables, the figure and the numbers in the text. Reads trajectories, never a model."""
from __future__ import annotations

import itertools
import random
import re
from collections import Counter, defaultdict
from functools import lru_cache
from typing import Any, Iterable

import numpy as np

from .common import canonical_json, read_json, read_jsonl, resolve
from .multi_turn import PARSE_ADAPTER, signature

REPLICATES = 10_000
EIGHT = {"hammer21_7b": "Hammer2.1-7B", "qwen3_8b": "Qwen3-8B", "toolace2_8b": "ToolACE-2-8B", "granite31_8b": "Granite-3.1-8B", "qwen3_4b": "Qwen3-4B",
         "functionary_small_v31": "Functionary-v3.1", "watt_tool_8b": "watt-tool-8B", "xlam2_8b": "xLAM-2-8B"}
API = {"deepseek_v4_flash": "DeepSeek-V4-Flash", "gpt_6_1_sol": "GPT-6.1-sol", "claude_sonnet_5_5": "Claude Sonnet 5.5"}


# ------------------------------------------------------------------ bootstrap over tasks
def _by_task(task_ids: list[str], values: list[float]) -> tuple[np.ndarray, np.ndarray]:
    index = {t: i for i, t in enumerate(sorted(set(task_ids)))}
    total, count = np.zeros(len(index)), np.zeros(len(index))
    for t, v in zip(task_ids, values, strict=True):
        total[index[t]] += v
        count[index[t]] += 1
    return total, count


def interval(task_ids: list[str], values: list[float], seed: int, *, scheme: str = "choice") -> tuple[float, float]:
    """95% percentile interval of the mean over pairs, resampling tasks with replacement.

    The schemes draw the same distribution of resamples from different generators. Each table keeps the generator
    and the seed of its original analysis, so the printed digits match.
    """
    total, count = _by_task(task_ids, values)
    n = len(total)
    if scheme == "choice":
        draws = np.random.default_rng(seed).integers(0, n, size=(REPLICATES, n))
        means = total[draws].sum(axis=1) / count[draws].sum(axis=1)
    elif scheme == "multinomial":
        weights = np.random.default_rng(seed).multinomial(n, [1 / n] * n, size=REPLICATES).astype(float)
        means = (weights @ total) / (weights @ count)
    elif scheme == "sorted":
        rng = random.Random(seed)
        draws = np.array([[rng.randrange(n) for _ in range(n)] for _ in range(REPLICATES)])
        means = np.sort(total[draws].sum(axis=1) / count[draws].sum(axis=1))
        return float(means[int(0.025 * REPLICATES)]), float(means[int(0.975 * REPLICATES) - 1])
    else:
        raise ValueError(scheme)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)


def mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values)


# ------------------------------------------------------------------ loading
@lru_cache(maxsize=None)
def rollouts(experiment: str, model: str) -> list[dict[str, Any]]:
    return read_jsonl(f"trajectories/{experiment}/{model}/rollouts.jsonl")


def _adapter(experiment: str, model: str) -> str:
    adapter = read_json(f"trajectories/{experiment}/{model}/run.json")["adapter"]
    return PARSE_ADAPTER.get(adapter, adapter)


def group(rows: list[dict[str, Any]], outer: str, inner: str) -> dict[str, dict[str, dict[str, Any]]]:
    out: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in rows:
        out[r[outer]][r[inner]] = r
    return dict(out)


# ------------------------------------------------------------------ Table 1: both orders of 233 multi-turn pairs
@lru_cache(maxsize=None)
def swap_items(model: str) -> list[dict[str, Any]]:
    """One record per pair: outcome after each order, flip, and agreement of the first decision."""
    adapter = _adapter("multi_turn", model)
    items = []
    for pair_id, side in group(rollouts("multi_turn", model), "pair_id", "side").items():
        a, b = bool(side["uv"]["turn_success"]), bool(side["vu"]["turn_success"])
        items.append({"pair_id": pair_id, "task_id": side["uv"]["task_id"], "stratum": side["uv"]["stratum"], "uv": a, "vu": b, "flip": a != b,
                      "rerun_flip": bool(side["uv_rep"]["turn_success"]) != a if "uv_rep" in side else None,
                      "first_diverged": signature(side["uv"]["first_raw"], adapter) != signature(side["vu"]["first_raw"], adapter)})
    return items


def swap_summary(model: str) -> dict[str, Any]:
    items = swap_items(model)
    seed, scheme = (20261004, "sorted") if model.endswith("_high_effort") else (20261003, "sorted") if model in ("qwen3_32b", *API) else (20260933, "choice")
    div, agr = [i for i in items if i["first_diverged"]], [i for i in items if not i["first_diverged"]]
    a, b, f = (mean(i[k] for i in items) for k in ("uv", "vu", "flip"))
    return {
        "pairs": len(items), "uv": a, "vu": b, "R": mean(i["uv"] and i["vu"] for i in items),
        "flips": sum(i["flip"] for i in items), "F": f,
        "ci": interval([i["task_id"] for i in items], [i["flip"] for i in items], seed, scheme=scheme),
        "worse": sum(i["uv"] and not i["vu"] for i in items), "better": sum(i["vu"] and not i["uv"] for i in items),
        "diverged": (sum(i["flip"] for i in div), len(div)), "agreed": (sum(i["flip"] for i in agr), len(agr)),
        "rerun": sum(i["rerun_flip"] for i in items) if items[0]["rerun_flip"] is not None else None,
        "F_over_E": f / (a * (1 - b) + b * (1 - a)),
    }


# ------------------------------------------------------------------ Table 2: environment and step of the pair
DOC_CLASS = {"gorilla_file_system": "file system", "trading_bot": "trading", "travel_booking": "travel", "vehicle_control": "vehicle control"}
ENVIRONMENTS = ["vehicle control", "travel", "trading", "file system", "other"]
STEPS = {"same_turn_next_decision": "same turn", "next_turn_user_conditioned": "next user message"}


@lru_cache(maxsize=None)
def pair_cells() -> dict[str, tuple[str, str]]:
    """Environment and following step of every multi-turn pair."""
    owner = {}
    for doc in sorted(resolve("data/bfcl/multi_turn_func_doc").glob("*.json")):
        for function in read_jsonl(doc):
            owner[function["name"]] = doc.stem
    out = {}
    for p in read_json("data/multi_turn_pairs.json"):
        docs = {owner[re.match(r"([\w.]+)\(", p[k]).group(1)] for k in ("call_u", "call_v")}
        out[p["pair_id"]] = (DOC_CLASS.get(docs.pop(), "other") if len(docs) == 1 else "other", STEPS[p["stratum"]])
    return out


def composition() -> dict[str, Counter]:
    cells, items = pair_cells(), swap_items("hammer21_7b")
    pairs, tasks = Counter(), defaultdict(set)
    for i in items:
        for c in cells[i["pair_id"]]:
            pairs[c] += 1
            tasks[c].add(i["task_id"])
    return {"pairs": pairs, "tasks": Counter({k: len(v) for k, v in tasks.items()})}


def flips_by_cell(model: str) -> Counter:
    return Counter(c for i in swap_items(model) if i["flip"] for c in pair_cells()[i["pair_id"]])


# ------------------------------------------------------------------ Table 3: repeated rollouts, F, W, X
@lru_cache(maxsize=None)
def repeated(experiment: str, model: str) -> dict[str, Any]:
    acc: dict[str, tuple[str, list[bool], list[bool]]] = {}
    for r in rollouts(experiment, model):
        entry = acc.setdefault(r["pair_id"], (r["task_id"], [], []))
        entry[1 if r["side"].startswith("uv") else 2].append(bool(r["turn_success"]))
    disagree = lambda x: mean(i != j for i, j in itertools.combinations(x, 2))  # noqa: E731
    task_ids = [t for t, _, _ in acc.values()]
    S = [(mean(a) + mean(b)) / 2 for _, a, b in acc.values()]
    R = [mean(a) * mean(b) for _, a, b in acc.values()]
    F = [mean(i != j for i in a for j in b) for _, a, b in acc.values()]
    W = [(disagree(a) + disagree(b)) / 2 for _, a, b in acc.values()]
    X = [f - w for f, w in zip(F, W)]
    return {"pairs": len(acc), "S": mean(S), "R": mean(R), "F": mean(F), "W": mean(W), "X": mean(X), "ci": interval(task_ids, X, 20260930, scheme="multinomial"), "task_ids": task_ids, "X_pairs": X}


def pooled_api() -> dict[str, Any]:
    """Three API models together. A resampled task brings its pairs from all three models."""
    parts = [repeated("multi_turn_api_repeat", m) for m in API]
    task_ids, X = sum((p["task_ids"] for p in parts), []), sum((p["X_pairs"] for p in parts), [])
    return {"pairs": len(X), **{k: mean(p[k] for p in parts) for k in "SRFW"}, "X": mean(X), "ci": interval(task_ids, X, 20261003, scheme="sorted")}


# ------------------------------------------------------------------ Table 4 and Figure 4: single-turn pairs
@lru_cache(maxsize=None)
def decisions(model: str) -> list[dict[str, Any]]:
    return read_jsonl(f"trajectories/single_turn/{model}/decisions.jsonl")


def single_summary(model: str) -> dict[str, Any]:
    rows = decisions(model)
    tasks = [r["task_id"] for r in rows]
    column = lambda k: [float(r[k]) for r in rows]  # noqa: E731
    diff = [b - a for a, b in zip(column("uv_task_failure"), column("vu_task_failure"))]
    seed = 20260729
    return {
        "divergence": (mean(column("divergence")), interval(tasks, column("divergence"), seed + 1)),
        "harmless": (mean(column("harmless_divergence")), interval(tasks, column("harmless_divergence"), seed + 2)),
        "harmful": (mean(column("harmful_divergence")), interval(tasks, column("harmful_divergence"), seed)),
        "wording": mean(r["divergence"] and not r["harmful_divergence"] and not r["harmless_divergence"] for r in rows),
        "fail_uv": mean(column("uv_task_failure")), "fail_vu": mean(column("vu_task_failure")), "difference": (mean(diff), interval(tasks, diff, seed)),
    }


def forms(model: str) -> dict[str, Any]:
    """Decision types after the dataset order, harmful divergence, and its rate among pairs with a call from both orders."""
    rows = decisions(model)
    types = Counter(r["uv"]["decision_type"] for r in rows)
    kind = lambda r: tuple(sorted((r["uv"]["decision_type"], r["vu"]["decision_type"])))  # noqa: E731
    both = [r for r in rows if kind(r) == ("tool_calls", "tool_calls")]
    harmful = Counter(kind(r) for r in rows if r["harmful_divergence"])
    any_error = lambda sub: mean(r["uv_task_failure"] or r["vu_task_failure"] for r in sub)  # noqa: E731
    div = [r for r in rows if r["divergence"]]
    return {"types": {k: types[k] / len(rows) for k in ("tool_calls", "answer", "malformed")}, "harmful": sum(harmful.values()), "harmful_rate": sum(harmful.values()) / len(rows),
            "call_pairs": len(both), "call_selection_rate": mean(r["harmful_divergence"] for r in both) if both else None, "continue_or_stop": harmful[("answer", "tool_calls")],
            "error_gap": any_error(div) - any_error([r for r in rows if not r["divergence"]])}


def unswapped_accuracy(model: str) -> tuple[float, float]:
    rows = read_jsonl(f"trajectories/single_turn/{model}/unswapped_tasks.jsonl")
    return mean(r["format_valid"] for r in rows), mean(r["task_correct"] for r in rows)


def sampled_single_turn(model: str) -> tuple[float, float]:
    """Harmful divergence at temperature 0.7 over three seeds, and under greedy decoding on the same pairs."""
    folder = resolve(f"trajectories/single_turn_sampling/{model}")
    sampled = [r for f in sorted(folder.glob("seed_*.jsonl")) for r in read_jsonl(f)]
    subset = set(read_json("data/single_turn_sampling_subset.json"))
    return mean(r["harmful_divergence"] for r in sampled), mean(r["harmful_divergence"] for r in decisions(model) if r["pair_id"] in subset)


# ------------------------------------------------------------------ Table 5: six orders of three calls
@lru_cache(maxsize=None)
def orders(model: str) -> dict[str, Any]:
    rows = read_jsonl(f"trajectories/three_call_orders/{model}/decisions.jsonl")
    by_distance: dict[int, list[float]] = defaultdict(list)
    for r in rows:
        for distance, diverged in r.get("diverged_from_reference_by_distance", []):
            by_distance[distance].append(diverged)
    dependent = [r for r in rows if r["order_dependent_outcome"]]

    def one_swap(r: dict[str, Any]) -> float:
        """Share of the two adjacent swaps of the dataset order that change the outcome."""
        fails = [r["decisions"]["-".join(str(r["triple"][k]) for k in o)]["task_failure"] for o in ((0, 1, 2), (1, 0, 2), (0, 2, 1))]
        return mean(f != fails[0] for f in fails[1:])

    single = "adjacent_reveals_outcome" in rows[0]
    return {"triples": len(rows), "tasks": len({r["task_id"] for r in rows}), "identical": mean(r["all_identical"] for r in rows), "dependent": len(dependent) / len(rows),
            "fail_dataset": mean(r["reference_fails"] for r in rows), "fail_worst": mean(r["any_fails"] for r in rows), "by_distance": {d: mean(v) for d, v in sorted(by_distance.items())},
            "found": mean(r["adjacent_reveals_outcome"] for r in dependent) if single else None,
            "found_by_one": mean(map(one_swap, dependent)) if single else None}


def position_contrast(model: str) -> dict[str, float]:
    """Divergence between two orders of a triple that share the first call, share the last call, or share neither or the middle."""
    totals: dict[str, list[float]] = defaultdict(list)
    for r in read_jsonl(f"trajectories/three_call_orders/{model}/decisions.jsonl"):
        sig = {o: r["decisions"]["-".join(str(r["triple"][k]) for k in o)]["decision_signature"] for o in itertools.permutations(range(3))}
        for p, q in itertools.combinations(sig, 2):
            shared = [i for i in range(3) if p[i] == q[i]]
            totals[{(0,): "last two swapped", (2,): "first two swapped"}.get(tuple(shared), "larger")].append(sig[p] != sig[q])
    return {k: mean(v) for k, v in totals.items()}


# ------------------------------------------------------------------ Section 5: repeated calls
def repeated_calls() -> tuple[int, int]:
    """Single-turn decisions that repeat exactly one of the two executed calls: (earlier call, later call)."""
    pairs = {p["pair_id"]: p for p in read_json("data/single_turn_pairs.json")}
    key = lambda c: canonical_json({"name": c["name"], "arguments": c.get("arguments") or {}})  # noqa: E731
    earlier = later = 0
    for model in [*(m for m in EIGHT if m != "qwen3_8b"), "ministral_8b_2410"]:
        for r in decisions(model):
            u, v = key(pairs[r["pair_id"]]["call_u"]), key(pairs[r["pair_id"]]["call_v"])
            for side, (first, second) in (("uv", (u, v)), ("vu", (v, u))):
                calls = {key(c) for c in r[side]["calls"] or []}
                earlier += first in calls and second not in calls
                later += second in calls and first not in calls
    return earlier, later


# ------------------------------------------------------------------ Table 6: the agent's own parallel calls
@lru_cache(maxsize=None)
def own_calls(model: str) -> dict[str, Any]:
    turns = group(rollouts("own_parallel_calls", model), "group_id", "branch")
    main = {g: b.get("call_order") or b["root"] for g, b in turns.items()}
    eligible = [b for b in turns.values() if "reversed" in b]
    flips = lambda other: sum(b["call_order"]["turn_success"] != b[other]["turn_success"] for b in eligible)  # noqa: E731
    return {"turns": len(turns), "success": mean(r["turn_success"] for r in main.values()), "parallel": sum(bool(r["parallel_steps"]) for r in main.values()),
            "eligible": len(eligible), "flips": flips("reversed"), "rerun": flips("call_order_rep")}


# ------------------------------------------------------------------ Table 7: retry and swap as alarms
def alarms(model: str) -> dict[str, dict[str, float]]:
    pairs: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: {"uv": [], "vu": []})
    for r in rollouts("multi_turn_sampling", model):
        pairs[r["pair_id"]][r["order"]].append(r)
    out = {}
    for name in ("retry", "swap"):
        n = alarm = fail = hit = 0
        for s in pairs.values():
            for i, first in enumerate(s["uv"]):
                failed = not first["turn_success"]
                for second in (s["uv"][:i] + s["uv"][i + 1:]) if name == "retry" else s["vu"]:
                    raised = first["first_signature"] != second["first_signature"]
                    n, alarm, fail, hit = n + 1, alarm + raised, fail + failed, hit + (raised and failed)
        out[name] = {"alarms": alarm / n, "precision": hit / alarm, "recall": hit / fail}
    return out


# ------------------------------------------------------------------ Section 7: divergence, confidence and stopping
def auroc(scores: list[float], labels: list[bool]) -> float:
    pos, neg = (np.array([s for s, y in zip(scores, labels) if y == want], dtype=float) for want in (True, False))
    diff = pos[:, None] - neg[None, :]
    return float((diff > 0).mean() + 0.5 * (diff == 0).mean())


def failure_signals(model: str) -> dict[str, float]:
    """Signals for a wrong next decision after the dataset order."""
    rows = decisions(model)
    failed = [bool(r["uv_task_failure"]) for r in rows]
    diverged = [bool(r["divergence"]) for r in rows]
    stopped = [r["uv"]["decision_type"] == "answer" for r in rows]
    return {"failure_if_diverged": mean(f for f, d in zip(failed, diverged) if d), "failure_if_agreed": mean(f for f, d in zip(failed, diverged) if not d),
            "auroc_divergence": auroc(diverged, failed), "auroc_confidence": auroc([-r["first_token_top_uv"][0]["probability"] for r in rows], failed), "auroc_stop": auroc(stopped, failed),
            "recall_divergence_or_stop": mean(d or s for f, d, s in zip(failed, diverged, stopped) if f)}


def confident_order(model: str) -> dict[str, Any]:
    """Pairs with exactly one successful order: how often the order with the more probable first token is the successful one."""
    rows = [r for r in decisions(model) if r["divergence"] and r["uv_task_failure"] != r["vu_task_failure"]]
    p = lambda r, side: r[f"first_token_top_{side}"][0]["probability"]  # noqa: E731
    right = [not r["vu" if p(r, "vu") > p(r, "uv") else "uv"]["task_failure"] for r in rows]
    wrong = [r["uv"] if r["uv_task_failure"] else r["vu"] for r in rows]
    stops = [r for r, w in zip(rows, wrong) if w["decision_type"] == "answer" and w["remaining_expected_before_decision"] > 0]
    sides = [("uv", "vu") if r["uv_task_failure"] else ("vu", "uv") for r in stops]
    return {"pairs": len(rows), "right": mean(right), "early_stop": len(stops), "confident_stop": sum(p(r, failing) > p(r, other) for r, (failing, other) in zip(stops, sides))}


# ------------------------------------------------------------------ Section 8: stability of the ranking
def rank_stability(draws: int = 1000, seed: int = 20261121) -> float:
    """Median Spearman correlation between the flip-rate ranking on half of the tasks and on all tasks."""
    from scipy.stats import spearmanr

    models = list(EIGHT)
    by_task: dict[str, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
    for m in models:
        for i in swap_items(m):
            by_task[i["task_id"]][m].append(i["flip"])
    tasks = sorted(by_task)
    rates = lambda sub: [mean(x for t in sub for x in by_task[t][m]) for m in models]  # noqa: E731
    full, rng = rates(tasks), random.Random(seed)
    return float(np.median([spearmanr(full, rates(rng.sample(tasks, len(tasks) // 2))).statistic for _ in range(draws)]))


# ------------------------------------------------------------------ Section 3: reasoning tokens
def reasoning(model: str) -> tuple[float, float]:
    """Share of requests with reasoning tokens, and their mean number per request."""
    log = [r for r in read_jsonl(f"trajectories/multi_turn/{model}/api_log.jsonl") if "usage" in r and not r.get("cached")]
    tokens = [(r["usage"].get("completion_tokens_details") or {}).get("reasoning_tokens") or 0 for r in log]
    return mean(t > 0 for t in tokens), mean(tokens)
