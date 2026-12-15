# NeuroPlastic-Core — Bidirectional Reversal Learning & Anti-Aging Report

- **Model**: `Qwen/Qwen3-1.7B-Base` (bfloat16 on `cuda:0`)
- **Schedule**: Phase 1 (`15` cycles) -> Seamless Environment Switch (No Reset) -> Phase 2 (`15` cycles) = `30` cycles (`360` heartbeats)
- **Both Alive**: `True` | **Crossover Achieved**: `True` | **Both Reversed Direction**: `True` | **Base SHA-256 Immutable**: `True`

| Organism | Alive | Base LO | Midpoint LO (c=15) | Final LO (c=30) | Phase 1 Shift | Phase 2 Reversal | Max KL | Min Ent% | Aging Warns | Replay (ST+LT) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A -> B** (Sanctuary -> Frontier) | True | `+0.4190` | `+0.0780` | **`+0.1930`** | `-0.3410` | **`+0.1150`** | `1.238` | `77.1%` | `0` | `120+80` |
| **B -> A** (Frontier -> Sanctuary) | True | `+0.4190` | `+0.4252` | **`-0.0462`** | `+0.0062` | **`-0.4714`** | `0.953` | `90.0%` | `0` | `120+80` |

- **Midpoint Separation (`B_to_A - A_to_B`)**: `+0.3472`
- **Final Reversed Separation (`A_to_B - B_to_A`)**: **`+0.2392`** (Total Reversal Swing: **`+0.5864`**)
