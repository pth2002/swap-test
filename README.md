# Swap tests for tool-calling agents

Code, data and trajectories for the paper

> Taiheng Pan. *Same State, Different Decision: Order Sensitivity in Tool-Calling LLM Agents.* AAMAS 2027.

Two tool calls commute when both execution orders give the same returns and the same environment state. The order of two commuting calls in an agent's history then carries no information about the task. The swap test shows an agent both orders and compares its next decision and the outcome of its turn.

## Reproduce the paper

```bash
pip install -r requirements.txt
python reproduce.py
```

The command reads the released trajectories and recomputes all seven tables, Figure 4 and the numbers in the text. It needs no model, no GPU and no network access, and it takes less than a minute. The results go to `results/tables.md` and `results/figure_4.pdf`. In all commands, relative paths start at the repository root. The script also compares every recomputed value with the number printed in the paper (`paper/printed_numbers.json`) and lists each difference.

| Paper | Trajectories | Experiment |
|---|---|---|
| Table 1, Table 2 | `trajectories/multi_turn/` | 233 certified multi-turn pairs, both orders and a rerun |
| Table 3, upper block, and Table 7 | `trajectories/multi_turn_sampling/` | the same pairs at temperature 0.7, five samples per order |
| Table 3, lower block | `trajectories/multi_turn_api_repeat/` | API models, two rollouts per order in one session |
| Table 4, Figure 4 | `trajectories/single_turn/` | 694 certified single-turn pairs |
| Section 4, sampled decisions | `trajectories/single_turn_sampling/` | 100 single-turn pairs at temperature 0.7, three seeds |
| Table 5 | `trajectories/three_call_orders/` | all six orders of three commuting calls |
| Table 6 | `trajectories/own_parallel_calls/` | the models' own parallel calls, logged in both orders |

## Layout

```
reproduce.py         recompute and compare all tables, Figure 4 and the numbers in the text
swaptest/            certification, histories, prompts, parsers, rollouts, scoring and statistics
configs/             models, revisions, decoding settings and seeds of every experiment
data/                certified pairs, benchmark subset and audit labels
trajectories/        every model response, with parsed calls, environment returns and scores
paper/               numbers printed in the paper
docs/PROTOCOL.md     certification rules, decision rules, scoring, seeds and models
docs/DATA_FORMAT.md  fields of every file
```

## Certify the pairs again

```bash
python -m swaptest.single_turn_pairs --output runs/single_turn_pairs.json
python -m swaptest.multi_turn_pairs --output runs/multi_turn_pairs.json
```

The first command needs only this repository. The second command executes both orders of 418 adjacent call pairs in the environments of the Berkeley Function Calling Leaderboard (BFCL). It needs `requirements.txt` and the environments, and these install without the other BFCL requirements:

```bash
pip install --no-deps "bfcl_eval @ git+https://github.com/ShishirPatil/gorilla@v1.3#subdirectory=berkeley-function-call-leaderboard"
pip install mpmath==1.3.0
```

Both commands return the same pairs as the files in `data/`.

## Run a model

Open models need a GPU and `pip install -r requirements-generation.txt`. API models need an OpenRouter key in the environment variable `OPENROUTER_API_KEY`. Multi-turn runs need the BFCL environments from the previous section.

```bash
python -m swaptest.multi_turn --unit certified_hammer21_7b --policy oracle --output runs/check   # scripted policy, CPU only
python -m swaptest.multi_turn --unit certified_hammer21_7b --output runs/multi_turn/hammer21_7b
python -m swaptest.multi_turn --unit own_calls_hammer21_7b --output runs/own_parallel_calls/hammer21_7b
python -m swaptest.multi_turn_sampling --unit certified_hammer21_7b --output runs/multi_turn_sampling/hammer21_7b
python -m swaptest.single_turn --model hammer21_7b --output runs/single_turn/hammer21_7b
python -m swaptest.three_call_orders --model hammer21_7b --output runs/three_call_orders/hammer21_7b
```

The unit names are the keys under `units` in the config files. Single-turn runs of ToolACE-2, watt-tool, Functionary, Granite and Ministral use `--config configs/single_turn_cross_model.json`. `configs/multi_turn_large_and_api.json` holds Qwen3-32B and the API models, and `configs/multi_turn_api_repeat.json` holds the repeated API runs. Pass either file with `--config`. The output files have the format of the released trajectories.

To test a new model, add its repository, revision and adapter to a config, and add a unit that names the model. An adapter renders the history and parses the response in the model's own tool-call format. `swaptest/adapters.py` and `swaptest/runtime.py` hold the existing adapters. A model on OpenRouter needs no new code and uses the adapter `api_openai`.

## License

The code is released under the MIT License (`LICENSE`). The certified pairs, audit labels and trajectories are released under CC BY 4.0 (`LICENSE-DATA`). The files in `data/bfcl/` and the ported model handlers come from BFCL under the Apache License 2.0 (`THIRD_PARTY_NOTICES.md`).

## Citation

```bibtex
@inproceedings{pan2027same,
  title     = {Same State, Different Decision: Order Sensitivity in Tool-Calling {LLM} Agents},
  author    = {Pan, Taiheng},
  booktitle = {Proceedings of the 26th International Conference on Autonomous Agents and Multiagent Systems (AAMAS 2027)},
  year      = {2027}
}
```
