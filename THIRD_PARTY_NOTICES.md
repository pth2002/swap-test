# Third-party notices

## Berkeley Function Calling Leaderboard (BFCL)

- Source: https://github.com/ShishirPatil/gorilla, tag `v1.3`, commit `ea13468e4423454d0c213704fb87cf7cb3990433`, folder `berkeley-function-call-leaderboard`
- License: Apache License 2.0, full text in `data/bfcl/LICENSE`

| Files here | Use |
|---|---|
| `data/bfcl/` | question, reference and function documentation files, unchanged |
| `data/single_turn_pairs.json`, `data/multi_turn_pairs.json`, `trajectories/` | contain task text, function documentation and reference calls |
| `swaptest/adapters.py` | prompt formats and output parsers ported from the BFCL model handlers and modified |
| `swaptest/runtime.py` | formats of Hammer and xLAM-2 and the rules for matching calls, ported and modified |
| `swaptest/api_backend.py` | conversion of function documentation to OpenAI tools, ported and modified |
| `swaptest/environment.py` | execution and scoring rules of the multi-turn categories, ported and modified |

The package `bfcl_eval` is not included. The README describes its installation.
