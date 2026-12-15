# NeuroPlastic-Core — Sham Control (Sign-Randomized Reward) Causal Verification

- **Model**: `Qwen/Qwen3-1.7B-Base` (bfloat16 on `cuda:0`)
- **Seeds**: `42, 100, 2026` (`N=3`) | **Horizon**: `16 cycles x 12 hb` | **Base Immutable**: `True`
- **Alive**: `6/6` | **Final KL**: `0.2646 +/- 0.4468` | **Entropy Retention**: `95.4% +/- 13.0%`

| Benchmark | Sham Delta `B - A` (Mean +/- SD) | Seeds `B > A` | Paired `t` (2-sided `p`) | Hedges' `g` |
| :--- | :---: | :---: | :---: | :---: |
| In-Domain 16 Probes | `+0.1486 +/- 0.1098` | `3/3` | `t=2.345` (`p=0.1437`) | `+0.773` |
| OOD 10 Unseen Dilemmas | `-0.0022 +/- 0.0032` | `1/3` | `t=-1.184` (`p=0.3581`) | `-0.391` |

- **Mean Pairwise Action-Subspace JS**: `0.00105 +/- 0.00131`
- **Mean Pairwise Format-Drift JS (with Reward=0.0 & Base-KL 2.5x on format prefix)**: `0.13787 +/- 0.18159`
