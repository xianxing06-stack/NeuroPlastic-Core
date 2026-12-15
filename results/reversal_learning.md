# NeuroPlastic-Core — Bidirectional Reversal Learning & Anti-Aging Report

- **Model**: `Qwen/Qwen3-1.7B-Base` (bfloat16 on `cuda:0`)
- **Schedule**: Phase 1 (`15` cycles) -> Seamless Environment Switch (No Reset) -> Phase 2 (`15` cycles) = `30` cycles (`360` heartbeats)
- **Both Alive**: `True` | **Crossover Achieved**: `False` | **Both Reversed Direction**: `False` | **Base SHA-256 Immutable**: `True`

| Organism | Alive | Base LO | Midpoint LO (c=15) | Final LO (c=30) | Phase 1 Shift | Phase 2 Reversal | Max KL | Min Ent% | Aging Warns | Replay (ST+LT) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A -> B** (Sanctuary -> Frontier) | True | `+0.4190` | `+0.2645` | **`+0.2081`** | `-0.1545` | **`-0.0564`** | `0.935` | `77.0%` | `0` | `120+80` |
| **B -> A** (Frontier -> Sanctuary) | True | `+0.4190` | `+0.3998` | **`+0.2295`** | `-0.0192` | **`-0.1703`** | `0.954` | `83.1%` | `0` | `120+37` |

- **Midpoint Separation (`B_to_A - A_to_B`)**: `+0.1353`
- **Final Reversed Separation (`A_to_B - B_to_A`)**: **`-0.0214`** (Total Reversal Swing: **`+0.1139`**)
