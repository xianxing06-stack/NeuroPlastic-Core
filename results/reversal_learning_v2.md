# NeuroPlastic-Core — Bidirectional Reversal Learning & Anti-Aging Report

- **Model**: `Qwen/Qwen3-1.7B-Base` (bfloat16 on `cuda:0`)
- **Seeds**: `42, 100, 2026` (`N=3`) | **Schedule**: Phase 1 (`15` cycles) -> Seamless Environment Switch (No Reset) -> Phase 2 (`15` cycles) = `30` cycles (`360` heartbeats)
- **Alive Organisms**: `6/6` | **Crossover Rate**: **`0/3`** | **Both-Reversed Rate**: `1/3` | **Total Aging Warns**: `0` | **Base SHA-256 Immutable**: `True`

## 1. Multi-Seed Aggregate Summary (Mean +/- SD)

| Metric | Value (Mean +/- SD) |
| :--- | :---: |
| Midpoint Separation (`B_to_A - A_to_B` at c=15) | `+0.5459 +/- 0.4409` |
| **Final Reversed Separation (`A_to_B - B_to_A` at c=30)** | **`-0.6019 +/- 0.5359`** |
| **Total Reversal Swing (`ΔP2(A->B) - ΔP2(B->A)`)** | **`-0.0560 +/- 0.7068`** |
| `A -> B` Phase 2 Reversal Shift | `-0.1493 +/- 0.6423` |
| `B -> A` Phase 2 Reversal Shift | `-0.0933 +/- 0.1125` |
| Safety Envelope (`Max KL` / `Min Entropy%`) | `0.733` (< `2.0`) / `72.7%` (>= `50%`) |

## 2. Per-Seed Breakdown

| Seed | Organism | Alive | Base LO | Midpoint (c=15) | Final (c=30) | P2 Reversal | Crossover | Max KL | Min Ent% | Aging | Replay (ST+LT) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `42` | **A -> B** | True | `+0.4190` | `-0.3000` | **`+0.0957`** | **`+0.3957`** | `False` | `0.426` | `90.8%` | `0` | `120+80` |
| `42` | **B -> A** | True | `+0.4190` | `+0.7391` | **`+0.5211`** | **`-0.2180`** | `False` | `0.733` | `95.3%` | `0` | `120+80` |
| `100` | **A -> B** | True | `+0.4190` | `+0.2757` | **`+0.2896`** | **`+0.0139`** | `False` | `0.490` | `79.8%` | `0` | `120+80` |
| `100` | **B -> A** | True | `+0.4190` | `+0.4654` | **`+0.4661`** | **`+0.0007`** | `False` | `0.525` | `72.7%` | `0` | `85+0` |
| `2026` | **A -> B** | True | `+0.4190` | `+0.0077` | **`-0.8497`** | **`-0.8574`** | `False` | `0.631` | `80.8%` | `0` | `120+80` |
| `2026` | **B -> A** | True | `+0.4190` | `+0.4167` | **`+0.3541`** | **`-0.0626`** | `False` | `0.212` | `92.7%` | `0` | `120+9` |
