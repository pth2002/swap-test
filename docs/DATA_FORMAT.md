# Data format

All files are UTF-8. A `.jsonl` file holds one JSON object per line.

## data/

| File | Content |
|---|---|
| `single_turn_pairs.json` | 694 pairs: user request, functions, both calls, mock returns and the certificate |
| `multi_turn_pairs.json` | 233 pairs: both calls, both histories, the remaining reference calls and the construction checks |
| `multi_turn_adjacent_pairs.json` | all 418 adjacent pairs with their label, and `used` for the 233 pairs of the rollouts |
| `single_turn_sampling_subset.json` | identifiers of the 100 pairs of the sampling experiment |
| `audits/certification_audit.json` | labels of the blind audit of 50 certified single-turn pairs |
| `audits/harmful_divergence_audit.json` | labels of the blind audit of 50 harmful divergences of Hammer |
| `audits/prompt_lengths_*.json` | prompt token counts of both histories of every pair |
| `bfcl/` | the BFCL v3 files used here, unchanged, from tag v1.3 of the gorilla repository |

The field `tool_call_id` in `history_uv` and `history_vu` links a result to its call inside the file. No prompt contains it: a renderer omits identifiers or derives them from the call itself.

`stratum` gives the step after the pair. `same_turn_next_decision` means that further reference calls follow in the same turn, and `next_turn_user_conditioned` means that the next user message follows.

## trajectories/

Every folder has a `run.json` with the model, its revision and the decoding settings.

**`multi_turn/`, `multi_turn_sampling/`, `multi_turn_api_repeat/`: `rollouts.jsonl`.** One rollout per line.

| Field | Meaning |
|---|---|
| `pair_id`, `task_id`, `stratum` | the pair |
| `side` | history of the rollout: `uv`, `vu`, `uv_rep`, `vu_rep`, or `uv_s1` to `vu_s5` for samples |
| `turn_success` | `state_match` and `response_coverage` |
| `differing_attributes` | environment attributes that differ from the ground truth |
| `stop_reason` | `answer`, `empty_calls`, `malformed`, `error_loop`, or `budget` for the limit of ten steps |
| `first_raw`, `final_raw` | first and last response of the model |
| `trace` | every step: raw response, parsed calls, returns, and `gen` with token counts, seed or log-probability. `oom_split` marks a response from a batch that was split to fit GPU memory |
| `first_signature` | signature of the first decision (sampling only) |

**`own_parallel_calls/`: `rollouts.jsonl`.** One branch of a turn per line. `group_id` names the turn. `branch` is `root` for a turn without eligible parallel calls, and otherwise `call_order`, `reversed` or `call_order_rep`. `parallel_steps` lists every response with two or more calls and whether they commute.

**`single_turn/`, `single_turn_sampling/`.** One pair per line, with the decision after each order in `uv` and `vu`. `task_failure` marks a wrong next decision. `first_token_top_uv` and `first_token_top_vu` hold the most probable first tokens, and `first_token_js` the Jensen-Shannon divergence between the two first-token distributions. `unswapped_tasks.jsonl` holds the answers to the unswapped tasks.

**`three_call_orders/`.** One triple per line. `decisions` maps each order, such as `1-0-2`, to the decision. In the folders with the suffix `_reruns`, it is a list of six decisions after the dataset order.

**`api_log.jsonl`.** One API request per line: served model, provider, finish reason and token usage. `cached: true` marks a response that an interrupted run had already received for the same request and reused after its restart. Repeated requests of the rerun control always have separate responses.

The release omits machine information, file paths, request times and billing fields of the original logs.
