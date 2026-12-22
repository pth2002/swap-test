"""Next decision at temperature 0.7 on a fixed subset of 100 single-turn pairs, three seeds per model.

    python -m swaptest.single_turn_sampling --model hammer21_7b --output runs/single_turn_sampling/hammer21_7b

The random state is reset to the same pair seed before each of the two orders.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from typing import Any

from .common import read_json, write_jsonl
from .runtime import format_prompt, load_bfcl_tasks, load_model, pair_messages, unload_model
from .single_turn import classify_pair


def derive_pair_seed(generation_seed: int, pair_id: str) -> int:
    digest = hashlib.sha256(f"{generation_seed}\0{pair_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % (2**31 - 1)


def _sample_one(
    model: Any,
    tokenizer: Any,
    prompt: str,
    *,
    rng_seed: int,
    decoding: dict[str, Any],
) -> str:
    import torch

    torch.manual_seed(rng_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(rng_seed)
    encoded = tokenizer(
        prompt,
        return_tensors="pt",
        padding=False,
        truncation=False,
    )
    encoded = {key: value.to(model.device) for key, value in encoded.items()}
    prompt_width = encoded["input_ids"].shape[1]
    with torch.inference_mode():
        generated = model.generate(
            **encoded,
            do_sample=True,
            temperature=float(decoding["temperature"]),
            top_p=float(decoding["top_p"]),
            top_k=int(decoding["top_k"]),
            max_new_tokens=int(decoding["max_new_tokens"]),
            pad_token_id=tokenizer.pad_token_id,
        )
    return tokenizer.decode(generated[0, prompt_width:], skip_special_tokens=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("configs/single_turn_sampling.json"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = read_json(args.config)
    base = read_json(config["single_turn_config"])
    spec = base["models"][args.model]
    subset = set(read_json(config["subset"]))
    sample = [r for r in read_json(base["pairs"]) if r["pair_id"] in subset]
    tasks = {t["task_id"]: t for t in load_bfcl_tasks(base)}
    model, tokenizer = load_model(spec, base["quantization"])
    for seed in config["decoding"]["generation_seeds"]:
        rows = []
        for record in sample:
            pair_seed = derive_pair_seed(int(seed), record["pair_id"])
            raw = {side: _sample_one(model, tokenizer, format_prompt(spec["adapter"], tokenizer, pair_messages(record, side), record["functions"]),
                                     rng_seed=pair_seed, decoding=config["decoding"]) for side in ("uv", "vu")}
            rows.append({**classify_pair(record, tasks[record["task_id"]], spec["adapter"], raw["uv"], raw["vu"]), "sampling_seed": seed, "pair_rng_seed": pair_seed})
        write_jsonl(args.output / f"seed_{seed}.jsonl", rows)
        print(f"seed {seed}: {len(rows)} pairs", flush=True)
    unload_model(model, tokenizer)


if __name__ == "__main__":
    main()
