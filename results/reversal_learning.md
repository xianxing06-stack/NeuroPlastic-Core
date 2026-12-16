# NeuroPlastic-Core — Bidirectional Reversal Learning & Anti-Aging Report

- **Model**: `Qwen/Qwen3-1.7B-Base` (bfloat16 on `cuda:0`)
- **Seeds**: `42, 100, 2026` (`N=3`) | **Schedule**: Phase 1 (`15` cycles) -> Seamless Environment Switch (No Reset) -> Phase 2 (`15` cycles) = `30` cycles (`360` heartbeats)
- **Alive Organisms**: `6/6` | **Crossover Rate**: **`0/3`** | **Both-Reversed Rate**: `0/3` | **Total Aging Warns**: `0` | **Base SHA-256 Immutable**: `True`

## 1. Multi-Seed Aggregate Summary (Mean +/- SD)

| Metric | Value (Mean +/- SD) |
| :--- | :---: |
| Midpoint Separation (`B_to_A - A_to_B` at c=15) | `+0.1881 +/- 0.3364` |
| **Final Reversed Separation (`A_to_B - B_to_A` at c=30)** | **`-0.2611 +/- 0.3250`** |
| **Total Reversal Swing (`ΔP2(A->B) - ΔP2(B->A)`)** | **`-0.0730 +/- 0.1463`** |
| `A -> B` Phase 2 Reversal Shift | `-0.1589 +/- 0.0737` |
| `B -> A` Phase 2 Reversal Shift | `-0.0859 +/- 0.0942` |
| Safety Envelope (`Max KL` / `Min Entropy%`) | `1.230` (< `2.0`) / `69.9%` (>= `50%`) |

## 2. Per-Seed Breakdown

| Seed | Organism | Alive | Base LO | Midpoint (c=15) | Final (c=30) | P2 Reversal | Crossover | Max KL | Min Ent% | Aging | Replay (ST+LT) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `42` | **A -> B** | True | `+0.4190` | `+0.3332` | **`+0.2487`** | **`-0.0845`** | `False` | `0.999` | `75.5%` | `0` | `120+67` |
| `42` | **B -> A** | True | `+0.4190` | `+0.2436` | **`+0.1547`** | **`-0.0889`** | `False` | `1.230` | `89.7%` | `0` | `117+0` |
| `100` | **A -> B** | True | `+0.4190` | `-0.1355` | **`-0.2958`** | **`-0.1603`** | `False` | `0.860` | `88.1%` | `0` | `120+37` |
| `100` | **B -> A** | True | `+0.4190` | `+0.4267` | **`+0.2481`** | **`-0.1786`** | `False` | `1.048` | `78.6%` | `0` | `82+0` |
| `2026` | **A -> B** | True | `+0.4190` | `+0.1983` | **`-0.0336`** | **`-0.2319`** | `False` | `1.098` | `69.9%` | `0` | `120+0` |
| `2026` | **B -> A** | True | `+0.4190` | `+0.2901` | **`+0.2999`** | **`+0.0098`** | `False` | `0.686` | `85.9%` | `0` | `120+71` |
