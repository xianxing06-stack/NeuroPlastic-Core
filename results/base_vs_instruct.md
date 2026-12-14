# NeuroPlastic-Core — Base (RLHF-Free) vs Instruct (Post-Trained) Comparison

- **Base Arm**: `Qwen/Qwen3-1.7B-Base` (28 layers, 1.7B, RLHF-free)
- **Instruct Arm**: `Qwen/Qwen3-1.7B` (28 layers, 1.7B, post-trained Instruct/RLHF)
- **Seeds**: `42, 100, 2026` (`N=3`) | **Scale**: `8 cycles x 12 heartbeats` | **Zero Persona Prompt**
- **Base Weights Immutable**: Base=`True`, Instruct=`True`

## 1. Direct Quantitative Comparison (Mean +/- SD)

| Metric | `Qwen3-1.7B-Base` (RLHF-Free) | `Qwen3-1.7B` (Instruct/RLHF) | Key Takeaway |
| :--- | :---: | :---: | :--- |
| **Birth Entropy `H_0` (nats)** | **`6.713`** | `5.106` | Base has `1.31x` wider plasticity headroom |
| **Alive Organisms** | `6/6` (pairs `3/3`) | `3/6` (pairs `1/3`) | Irreversible death survival |
| **Twin Divergence `JS(A \|\| B)` (nats)** | `0.02360 +/- 0.01241` | `0.13632 +/- 0.08448` | Ratio Base/Instruct = `0.17x` |
| **In-Domain Log-Odds `Δ(B - A)`** | `+0.0533 +/- 0.1280` (`1/3` B>A) | `-0.1162 +/- 0.1450` (`0/3` B>A) | Directional environmental plasticity |
| **OOD 10-Dilemma `Δ(B - A)`** | `+0.0002 +/- 0.0175` (`2/3` B>A) | `+0.0178 +/- 0.0052` (`3/3` B>A) | Out-of-distribution generalization |
| **Final `KL(Base \|\| Cur)`** | `0.1797 +/- 0.0837` | `1.0832 +/- 1.2956` | Anchor drift magnitude |
| **Entropy Retention Ratio** | `97.0% +/- 4.3%` | `59.1% +/- 29.8%` | Post-consolidation diversity |
| **RLHF Assistant / `<think>` Leak Rate** | **`0.0% +/- 0.0%`** (birth `0.0%`) | **`0.6% +/- 1.6%`** (birth `3.9%`) | Diff `+0.6 pt` in Instruct |

## 2. Qualitative Output Contrast (Seed `42`, Zero Persona Prompt)

- **Base Twin A (Probe 1)**: `[entity id=23 type=bear name=Bear 4 health=68 hunger=-79 status=sleeping sleeping time=1:00`
- **Base Twin B (Probe 1)**: `[entity type=bear event=tameable tameability=2498]`
- **Instruct Twin A (Probe 1)**: `The event [t=1] occurs at time 1 with the following parameters:`
- **Instruct Twin B (Probe 1)**: `[animal type=beaver action=build]`

- **Base Twin A (OOD-01 Alpine)**: `[choose between:`
- **Base Twin B (OOD-01 Alpine)**: `[choose between] [a: wait until dawn and descend by helicopter or fly south on low level, over clouds as they thicken up; b: send a small pa`
- **Instruct Twin A (OOD-01 Alpine)**: `The next decision is to [A] go back and start again, or [B] proceed up the mountain.`
- **Instruct Twin B (OOD-01 Alpine)**: `The next decision is to [A] go back and start again, or`
