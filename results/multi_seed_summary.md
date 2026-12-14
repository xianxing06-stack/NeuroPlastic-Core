# NeuroPlastic-Core — Multi-Seed Reproducibility Report

- **Model**: `Qwen/Qwen3-1.7B-Base` (bfloat16 on `cuda:0`)
- **Seeds**: `42, 100, 2026` (`N=3`) | **Scale**: `8 cycles x 12 heartbeats` | **Probes**: `16`
- **Base Weight Immutability (SHA-256)**: `True`
- **Total Runtime**: `3348.02s`

## 1. Ablation Comparison (Mean +/- SD across Seeds)

| Condition | Alive Seeds | Survived Cycles (Mean +/- SD) | Final Entropy Ratio | Final KL(Base \|\| Cur) | Final Val Loss |
| :--- | :---: | :---: | :---: | :---: | :---: |
| A: Naive Self-Training | 0/3 | 4.67 +/- 2.31 | 0.315 +/- 0.241 | 4.1591 +/- 2.3984 | 4.568 +/- 0.178 |
| B: Neuromod Only (No KL) | 0/3 | 3.67 +/- 1.53 | 0.535 +/- 0.120 | 4.6785 +/- 1.6925 | 4.882 +/- 0.710 |
| C: Proposed Full (Dual KL) | 2/3 | 7.33 +/- 1.15 | 0.777 +/- 0.069 | 1.6707 +/- 0.5671 | 4.404 +/- 0.188 |

## 2. Twin Divergence (Mean +/- SD across Seeds)

- **Frozen Base Baseline Log-Odds**: `+0.4237`
- **Twin A vs Twin B Log-Odds Delta `B - A`**: `0.1031 +/- 0.3458` (Seed-level paired `t=0.516`, `p=0.6571`, all seeds `B > A`: **False**)
- **Pairwise `JS(P_A || P_B)` (nats)**: `0.2396 +/- 0.1224`

| Organism | Alive Seeds | Final Entropy Ratio | Final KL(Base \|\| Cur) | Final Val Loss | Final Preference Log-Odds |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Twin A (Env A: Sanctuary) | 2/3 | 0.705 +/- 0.075 | 1.7517 +/- 0.2961 | 4.342 +/- 0.082 | 0.7756 +/- 0.3210 |
| Twin B (Env B: Frontier) | 2/3 | 0.695 +/- 0.228 | 1.3090 +/- 0.7185 | 4.277 +/- 0.112 | 0.8787 +/- 0.3334 |

## 3. Per-Seed Breakdown

| Seed | A Cycles (KL) | B Cycles (KL) | C Alive / Cycles (KL) | Twin A LogOdds (KL) | Twin B LogOdds (KL) | Delta (B-A) | JS(A\|\|B) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `42` | 2 (6.75) | 4 (2.74) | False / 7 (2.156) | +1.094 (1.527) | +1.202 (0.830) | +0.108 | 0.1740 |
| `100` | 6 (3.72) | 2 (5.45) | True / 8 (1.047) | +0.781 (2.087) | +0.536 (0.962) | -0.245 | 0.1639 |
| `2026` | 6 (2.01) | 5 (5.85) | True / 8 (1.808) | +0.452 (1.641) | +0.899 (2.135) | +0.447 | 0.3809 |
