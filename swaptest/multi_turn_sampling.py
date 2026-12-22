"""Repeated multi-turn rollouts at temperature 0.7, five independent samples per order (Tables 3 and 7).

    python -m swaptest.multi_turn_sampling --unit certified_hammer21_7b --output runs/multi_turn_sampling/hammer21_7b
    python -m swaptest.multi_turn_sampling --unit certified_qwen3_32b --shard 0 --nshards 3 --output runs/multi_turn_sampling/qwen3_32b_0

Every row of a batch draws from its own generator, seeded with sha256(base_seed, model, pair_id, side, step), so
batching does not couple the random streams of different trajectories. Work proceeds over a fixed random
permutation of the tasks, and a finished block is written to disk before the next one starts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any

from .adapters import NATIVE_ADAPTERS
from .common import read_json, resolve, write_json, write_jsonl
from .environment import bfcl_utils
from .multi_turn import build_certified, load_model_for_unit, parse_adapter, render, signature


def derive_seed(base_seed: int, model: str, pair_id: str, side: str, step: int) -> int:
    blob = f"{base_seed}\0{model}\0{pair_id}\0{side}\0{step}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(blob).digest()[:8], "big") % (2**63 - 1)


def task_permutation(task_ids: list[str], base_seed: int) -> list[str]:
    ids = sorted(set(task_ids))
    random.Random(base_seed).shuffle(ids)
    return ids


def make_sampling_generator(model: Any, tokenizer: Any, *, batch_size: int, max_new_tokens: int, temperature: float,
                            top_p: float, top_k: int, skip_special_tokens: bool, label: str):
    import torch
    from transformers import LogitsProcessor, LogitsProcessorList

    if top_p != 1.0 or top_k != 0:
        raise ValueError("only pure temperature sampling (top_p=1.0, top_k=0) is implemented")

    stop_ids: set[int] = set()
    for value in (tokenizer.eos_token_id, tokenizer.pad_token_id, getattr(model.generation_config, "eos_token_id", None)):
        if isinstance(value, int):
            stop_ids.add(value)
        elif isinstance(value, (list, tuple)):
            stop_ids.update(int(v) for v in value)

    class RowSampler(LogitsProcessor):
        def __init__(self, seeds: list[int]) -> None:
            self.gens = []
            for s in seeds:
                g = torch.Generator(device=model.device)
                g.manual_seed(int(s))
                self.gens.append(g)
            self.chosen_lp: list[list[float]] = []
            self.top1_lp: list[list[float]] = []

        def __call__(self, input_ids, scores):
            raw = scores.float()
            logp = torch.log_softmax(raw, dim=-1)
            probs = torch.softmax(raw / temperature, dim=-1)
            toks = torch.cat([torch.multinomial(probs[i], 1, generator=self.gens[i]) for i in range(probs.shape[0])])
            self.chosen_lp.append(logp.gather(1, toks[:, None]).squeeze(1).tolist())
            self.top1_lp.append(logp.max(dim=-1).values.tolist())
            forced = torch.full_like(scores, float("-inf"))
            forced.scatter_(1, toks[:, None], 0.0)
            return forced

    def generate(prompts: list[str], seeds: list[int]) -> list[dict[str, Any]]:
        outputs: list[dict[str, Any]] = []
        for start in range(0, len(prompts), batch_size):
            outputs.extend(chunk_safe(prompts[start:start + batch_size], seeds[start:start + batch_size]))
            print(f"{label}: {min(start + batch_size, len(prompts))}/{len(prompts)}", flush=True)
        return outputs

    def chunk_safe(chunk, seeds):
        try:
            return chunk_gen(chunk, seeds)
        except torch.OutOfMemoryError:
            pass
        import gc
        gc.collect()
        torch.cuda.empty_cache()
        if len(chunk) == 1:
            raise RuntimeError("CUDA out of memory on a single prompt")
        half = len(chunk) // 2
        outs = chunk_safe(chunk[:half], seeds[:half]) + chunk_safe(chunk[half:], seeds[half:])
        for o in outs:
            o["oom_split"] = True
        return outs

    def chunk_gen(chunk, seeds):
        encoded = tokenizer(chunk, padding=True, return_tensors="pt")
        encoded = {k: v.to(model.device) for k, v in encoded.items()}
        width = encoded["input_ids"].shape[1]
        sampler = RowSampler(seeds)
        with torch.inference_mode():
            sequences = model.generate(**encoded, do_sample=False, max_new_tokens=max_new_tokens, pad_token_id=tokenizer.pad_token_id,
                                       logits_processor=LogitsProcessorList([sampler]))
        if not isinstance(sequences, torch.Tensor):
            sequences = sequences.sequences
        n = sequences.shape[0]
        outs = []
        for row in range(n):
            ids = sequences[row, width:].tolist()
            s, c, done = 0.0, 0, False
            for t, tok in enumerate(ids):
                if t >= len(sampler.chosen_lp):
                    break
                if tok in stop_ids:
                    done = True
                    break
                s += float(sampler.chosen_lp[t][row])
                c += 1
            outs.append({
                "text": tokenizer.decode(sequences[row, width:], skip_special_tokens=skip_special_tokens),
                "n_tokens": c, "sum_logprob": s, "mean_logprob": (s / c) if c else None,
                "first_token_logprob": float(sampler.chosen_lp[0][row]) if sampler.chosen_lp else None,
                "first_token_top1_logprob": float(sampler.top1_lp[0][row]) if sampler.top1_lp else None,
                "truncated": not done, "seed": int(seeds[row]),
            })
        del sequences
        return outs

    return generate


def run_block(trajs, *, spec, tokenizer, generate, base_seed: int, model_name: str, max_steps: int, max_err: int) -> None:
    adapter = parse_adapter(spec)
    while active := [t for t in trajs if t.active]:
        prompts = [render(spec, tokenizer, t.messages, t.functions) for t in active]
        seeds = [derive_seed(base_seed, model_name, t.pair["pair_id"], t.side, len(t.steps)) for t in active]
        for traj, out in zip(active, generate(prompts, seeds), strict=True):
            traj.step(out["text"], adapter, max_steps=max_steps, max_consecutive_error_steps=max_err)
            traj.steps[-1]["gen"] = {k: v for k, v in out.items() if k != "text"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("configs/multi_turn_sampling.json"))
    parser.add_argument("--unit", required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--nshards", type=int, default=1)
    parser.add_argument("--block-tasks", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    config = read_json(args.config)
    unit, decoding = config["units"][args.unit], config["decoding"]
    model_name = unit["model"]
    spec = config["models"][model_name]
    gen = {**config["generation"], **unit.get("generation", {})}
    sides = [f"{order}_s{r}" for order in ("uv", "vu") for r in range(1, int(decoding["samples_per_order"]) + 1)]
    pairs = read_json(config["inputs"]["multi_turn_pairs"])
    mine = [t for i, t in enumerate(task_permutation([p["task_id"] for p in pairs], int(decoding["base_seed"]))) if i % args.nshards == args.shard]
    out = resolve(args.output)
    done = {json.loads(line)["task_id"] for f in (out / "blocks").glob("*.jsonl") for line in f.read_text(encoding="utf-8").splitlines()}
    todo = [t for t in mine if t not in done]
    model, tokenizer = load_model_for_unit(spec, unit.get("quant", "nf4"), config["quantization"])
    generate = make_sampling_generator(model, tokenizer, batch_size=int(gen["batch_size"]), max_new_tokens=int(gen["max_new_tokens"]), temperature=float(decoding["temperature"]),
                                       top_p=float(decoding["top_p"]), top_k=int(decoding["top_k"]), skip_special_tokens=spec["adapter"] not in NATIVE_ADAPTERS, label=args.unit)
    write_json(out / "run.json", {"unit": args.unit, **unit, "model_spec": spec, "generation": gen, "decoding": decoding, "sides": sides, "rollout": config["rollout"]})
    utils = bfcl_utils()
    for b in range(0, len(todo), args.block_tasks):
        block = set(todo[b:b + args.block_tasks])
        trajs, truths = build_certified(config, utils, sides, limit=None, task_ids=block)
        run_block(trajs, spec=spec, tokenizer=tokenizer, generate=generate, base_seed=int(decoding["base_seed"]), model_name=model_name,
                  max_steps=int(config["rollout"]["max_steps"]), max_err=int(config["rollout"]["max_consecutive_error_steps"]))
        rows = []
        for t in trajs:
            row = t.score(*truths[f"{t.pair['task_id']}:{int(t.pair['target_turn'])}"])
            order, _, rep = t.side.partition("_s")
            rows.append({**row, "order": order, "rep": int(rep), "seed": t.steps[0]["gen"]["seed"], "n_steps": len(t.steps), "first_signature": signature(row["first_raw"], parse_adapter(spec))})
        write_jsonl(out / "blocks" / f"{len(done) + b:04d}_{todo[b]}.jsonl", rows)
        print(f"{min(b + args.block_tasks, len(todo))}/{len(todo)} tasks", flush=True)
    files = sorted((out / "blocks").glob("*.jsonl"))
    (out / "rollouts.jsonl").write_text("".join(f.read_text(encoding="utf-8") for f in files), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
