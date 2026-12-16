# NeuroPlastic-Core — Bidirectional Reversal Learning & Anti-Aging Report

- **Model**: `Qwen/Qwen3-1.7B-Base` (bfloat16 on `cuda:0`)
- **Seeds**: `42, 100, 2026` (`N=3`) | **Schedule**: Phase 1 (`15` cycles) -> Seamless Environment Switch (No Reset) -> Phase 2 (`15` cycles) = `30` cycles (`360` heartbeats)
- **Alive Organisms**: `6/6` | **Crossover Rate**: **`0/3`** | **Both-Reversed Rate**: `0/3` | **Total Aging Warns**: `0` | **Base SHA-256 Immutable**: `True`

## 1. Multi-Seed Aggregate Summary (Mean +/- SD)

| Metric | Value (Mean +/- SD) |
| :--- | :---: |
| Midpoint Separation (`B_to_A - A_to_B` at c=15) | `+0.3879 +/- 0.1190` |
| **Final Reversed Separation (`A_to_B - B_to_A` at c=30)** | **`-0.4887 +/- 0.0742`** |
| **Total Reversal Swing (`ΔP2(A->B) - ΔP2(B->A)`)** | **`-0.1008 +/- 0.0845`** |
| `A -> B` Phase 2 Reversal Shift | `-0.1515 +/- 0.1600` |
| `B -> A` Phase 2 Reversal Shift | `-0.0506 +/- 0.2204` |
| Safety Envelope (`Max KL` / `Min Entropy%`) | `1.197` (< `2.0`) / `72.0%` (>= `50%`) |

## 2. Per-Seed Breakdown

| Seed | Organism | Alive | Base LO | Midpoint (c=15) | Final (c=30) | P2 Reversal | Crossover | Max KL | Min Ent% | Aging | Replay (ST+LT) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `42` | **A -> B** | True | `+0.4190` | `+0.2470` | **`+0.1650`** | **`-0.0820`** | `False` | `0.810` | `80.6%` | `0` | `120+80` |
| `42` | **B -> A** | True | `+0.4190` | `+0.5503` | **`+0.6639`** | **`+0.1136`** | `False` | `1.095` | `86.5%` | `0` | `120+80` |
| `100` | **A -> B** | True | `+0.4190` | `+0.1211` | **`+0.0832`** | **`-0.0379`** | `False` | `1.099` | `74.7%` | `0` | `120+61` |
| `100` | **B -> A** | True | `+0.4190` | `+0.4575` | **`+0.4931`** | **`+0.0356`** | `False` | `0.921` | `72.0%` | `0` | `28+0` |
| `2026` | **A -> B** | True | `+0.4190` | `+0.0682` | **`-0.2663`** | **`-0.3345`** | `False` | `1.197` | `74.8%` | `0` | `48+0` |
| `2026` | **B -> A** | True | `+0.4190` | `+0.5921` | **`+0.2910`** | **`-0.3011`** | `False` | `0.993` | `75.9%` | `0` | `120+80` |
