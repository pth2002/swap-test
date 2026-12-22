# Protocol

The notation follows the paper. *uv* is the order in the dataset, and *vu* is the swapped order. *uv_rep* and *vu_rep* are second rollouts from the same history.

## Certified pairs

**Single-turn pairs.** The candidates are all pairs of reference calls within a task of the BFCL v3 categories `parallel` and `parallel_multiple`. A pair is certified under two conditions:

1. *No dataflow.* No argument of either call refers to the output of the other call. The check covers explicit references in argument values and optional parameters left at their default whose name matches the other function.
2. *Read-only calls.* The name and the description of both functions indicate a read-only effect. A function without a clear effect disqualifies the pair.

This gives 694 pairs over 262 tasks. The returns shown in the histories are deterministic mock returns, a hash identifier and a success flag.

**Multi-turn pairs.** The candidates are all 418 pairs of adjacent calls within a turn of BFCL's 200 multi-turn tasks. Each pair is executed in both orders after the calls that precede it, from a reset environment. The pair commutes when each call returns the same value in both orders and the final states are equal. File modification times are excluded from the state. An error or a timeout of 30 seconds in either order leaves the pair uncertified. Of the 418 pairs, 256 commute, 32 depend on each other, and 130 are uncertified. A pair enters the rollouts when a later decision exists: further reference calls in the same turn (113 pairs) or a next user message with reference calls (120 pairs). A next user message that refers to the position of an earlier call would exclude the pair, and no pair is excluded by this rule. `data/multi_turn_adjacent_pairs.json` lists the label of all 418 pairs.

**Three calls.** Every task with at least four reference calls contributes all triples of calls with three certified pairs. This gives 239 triples over 61 tasks.

## Histories

The two histories of a pair are identical except for the order of the two call and result blocks. Call identifiers are omitted or derived from the call itself. Prompt token counts of the two histories are equal for every pair (`data/audits/prompt_lengths_*.json`, Hammer and xLAM for all pairs, Qwen3-4B for the single-turn pairs).

Each model reads the history in its own tool-call format. Some formats accept one call per assistant message. In multi-turn runs these models receive their own parallel calls as consecutive single-call entries, each followed by its result.

## Decisions

The signature of a decision is the set of its (name, arguments) tuples in canonical JSON. Text answers and malformed outputs are decision types of their own, and text answers are compared after normalization of case and whitespace. Two sides diverge when their signatures differ.

- *Harmful divergence.* At least one side is wrong: a wrong or premature next decision, a repeated call, or a call to a nonexistent tool or parameter.
- *Harmless divergence.* Both sides issue correct calls.
- *Wording divergence.* No reference calls remain, and both sides answer in different words.

## Rollouts and scoring

A rollout rebuilds the environment, replays the executed prefix and lets the agent continue with real returns. It stops at a text answer, an empty call list, a malformed output, two consecutive steps with errors on every call, or ten steps. A turn succeeds under BFCL's multi-turn rule: every public attribute of every environment object equals the ground-truth environment, and all reference responses appear among the agent's responses.

**Own parallel calls.** Each of the 742 turns starts from its reference prefix. The model then continues with its own calls. The turn branches at the first response with two or more calls that commute from the current state. The three branches log the results in call order, in reverse order, and in call order again.

## Models and decoding

The configs list the repository and the revision of every model. Open models run with NF4 4-bit weights, double quantization and bfloat16 compute, unless a unit sets `"quant": "bf16"`. Qwen3-8B and the greedy runs of Qwen3-32B use the files of the ModelScope release, and the sampled runs of Qwen3-32B use the Hugging Face release. The configs give SHA-256 hashes of the Qwen3-8B files and of the Hugging Face files of Qwen3-32B.

A model enters the single-turn comparison when it reaches 90% format accuracy and 50% task accuracy on the unswapped tasks. All eight models pass.

Two models of the multi-turn set do not enter the comparison. The chat template of Ministral-8B rejects the consecutive user turns in BFCL's multi-turn reference histories. Qwen2.5-Coder-7B-Instruct completed none of the 233 turns in its native template. MiniCPM3-4B and Phi-4-mini require remote code that is incompatible with the library version of the study. The single-turn results of ToolACE-2, watt-tool, Functionary, Granite and Ministral come from a rerun with output parsers corrected for end-of-turn padding tokens and for the call separator of ToolACE-2.

## Seeds and intervals

| Quantity | Seed |
|---|---|
| Single-turn sampling, three generation seeds | 20260809, 20260810, 20260811 |
| Multi-turn sampling, base seed | 20261121 |
| Intervals, Table 1, eight models and their variants | 20260933 |
| Intervals, Table 1, Qwen3-32B and API models | 20261003 |
| Intervals, Table 1, high reasoning effort | 20261004 |
| Intervals, Table 3 | 20260930, pooled row 20261003 |
| Intervals, Table 4 | 20260729 to 20260731 |
| Ranking stability | 20261121 |
| Audit of harmful cases | 20260730 |

Single-turn sampling restores the same random state before both orders of a pair. Multi-turn sampling gives every trajectory its own random stream. The decoding is temperature 0.7 with top-p 1 and no top-k limit.

The single-turn sampling subset holds the 53 `parallel` and 47 `parallel_multiple` pairs with the lowest SHA-256 hash of a fixed string and the pair identifier (`data/single_turn_sampling_subset.json`).

All intervals are 95% percentile bootstrap intervals with 10,000 replicates that resample tasks. A resampled task brings all its pairs, and in the pooled API row it brings its pairs from all three models.
