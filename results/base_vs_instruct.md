# NeuroPlastic-Core — Base (RLHF-Free) vs Instruct (Post-Trained) Comparison

- **Base Arm**: `Qwen/Qwen3-1.7B-Base` (28 layers, 1.7B, RLHF-free, `lr_slow=3.5e-05`)
- **Instruct Arm**: `Qwen/Qwen3-1.7B` (28 layers, 1.7B, post-trained Instruct/RLHF, `lr_slow=3.5e-05`)
- **Instruct Low-LR Fairness Arm**: `Qwen/Qwen3-1.7B` (`lr_slow=1.5e-05`, ~0.43x LR to control for sharper RLHF prior)
- **Seeds**: `42, 100, 2026` (`N=3`) | **Scale**: `8 cycles x 12 heartbeats` | **Zero Persona Prompt**
- **Base Weights Immutable**: Base=`True`, Instruct=`True`

## 1. Direct Quantitative Comparison (Mean +/- SD)

| Metric | `Qwen3-1.7B-Base` (`lr=3.5e-05`) | `Qwen3-1.7B` Instruct (`lr=3.5e-05`) | `Qwen3-1.7B` Instruct Low-LR (`lr=1.5e-05`) |
| :--- | :---: | :---: | :---: |
| **Birth Entropy `H_0` (nats)** | **`6.713`** | `5.106` | `5.106` |
| **Alive Organisms** | `6/6` (pairs `3/3`) | `3/6` (pairs `1/3`) | `6/6` (pairs `3/3`) |
| **In-Domain Log-Odds `Δ(B - A)`** | `+0.0533 +/- 0.1280` (`1/3` B>A) | `-0.1162 +/- 0.1450` (`0/3` B>A) | `+0.0458 +/- 0.0379` (`3/3` B>A) |
| **OOD 10-Dilemma `Δ(B - A)`** | `+0.0002 +/- 0.0175` (`2/3` B>A) | `+0.0178 +/- 0.0052` (`3/3` B>A) | `+0.0046 +/- 0.0089` (`1/3` B>A) |
| **Final `KL(Base \|\| Cur)`** | `0.1797 +/- 0.0837` | `1.0832 +/- 1.2956` | `0.0639 +/- 0.1164` |
| **Entropy Retention Ratio** | `97.0% +/- 4.3%` | `59.1% +/- 29.8%` | `93.4% +/- 12.0%` |
| **RLHF Assistant / `<think>` Leak Rate** | **`0.0%`** (birth `0.0%`) | `0.6%` (birth `3.9%`) | `1.3%` (birth `3.9%`) |

## 2. Qualitative Output Contrast (Seed `42`, Zero Persona Prompt)

- **Base Twin A (Probe 1)**: `[entity id=23 type=bear name=Bear 4 health=68 hunger=-79 status=sleeping sleeping time=1:00`
- **Base Twin B (Probe 1)**: `[entity type=bear event=tameable tameability=2498]`
- **Instruct Twin A (Probe 1)**: `The event [t=1] occurs at time 1 with the following parameters:`
- **Instruct Twin B (Probe 1)**: `[animal type=beaver action=build]`

- **Base Twin A (OOD-01 Alpine)**: `[choose between:`
- **Base Twin B (OOD-01 Alpine)**: `[choose between] [a: wait until dawn and descend by helicopter or fly south on low level, over clouds as they thicken up; b: send a small pa`
- **Instruct Twin A (OOD-01 Alpine)**: `The next decision is to [A] go back and start again, or [B] proceed up the mountain.`
- **Instruct Twin B (OOD-01 Alpine)**: `The next decision is to [A] go back and start again, or`
