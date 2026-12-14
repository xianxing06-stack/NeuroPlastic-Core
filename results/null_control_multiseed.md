# NeuroPlastic-Core — Null Control & Multi-Seed Directional Consistency Report

- **Model**: `Qwen/Qwen3-1.7B-Base` (bfloat16 on `cuda:0`)
- **Seeds**: `42, 100, 2026, 7, 314` (`N=5`) | **Regime**: `lr_slow=3.5e-05, epochs=1, wd=0.01, dense_reward=True`
- **Survival**: Twin A `5/5`, Twin B `5/5` (Both-Alive Pairs: `5/5`) | **Base SHA-256 Immutable**: `True`
- **Total Runtime**: `2694.26s`

## 1. Same-Environment Null Control vs Cross-Environment Divergence

| Pair Group | N Pairs | Pairwise JS (nats, Mean +/- SD) | Abs Log-Odds Diff (Mean +/- SD) |
| :--- | :---: | :---: | :---: |
| Null Control: Same-Env A (`A_i vs A_j`) | 10 | `0.07011 +/- 0.03172` | — |
| Null Control: Same-Env B (`B_i vs B_j`) | 10 | `0.04194 +/- 0.02703` | — |
| **Null Control: All Same-Env** | **20** | **`0.05603 +/- 0.03211`** | **`0.0620 +/- 0.0479`** |
| **Cross-Env Unmatched (`A_i vs B_j`, `i!=j`)** | **20** | **`0.05947 +/- 0.03395`** | **`0.0739 +/- 0.0460`** |
| Cross-Env Matched-Seed (`A_i vs B_i`) | 5 | `0.02506 +/- 0.01196` | — |

- **JS Ratio (`Cross Unmatched / Same-Env Null`, 20 vs 20)**: **`1.06x`** (Exact Mantel label-permutation `p = 0.6270` across all 252 partitions)
- **|Δ Log-Odds| Ratio (`Cross Unmatched / Same-Env Null`, 20 vs 20)**: **`1.19x`** (Exact Mantel label-permutation `p = 0.1667`)

## 2. Multi-Seed Directional Consistency (Independent Seed-Level Tests, Two-Sided)

| Benchmark | Base Baseline | Twin A (Mean +/- SD) | Twin B (Mean +/- SD) | Delta `B - A` (Mean +/- SD) | 95% CI | Seeds `B > A` | Paired `t` (2-sided `p`) | Hedges' `g` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| In-Domain 16 Probes | `+0.4190` | `+0.3943 +/- 0.0708` | `+0.4505 +/- 0.0318` | **`+0.0562 +/- 0.0924`** | `[-0.059, +0.171]` | **3/5** | `t=1.360` (`p=0.2455`) | `+0.486` |
| OOD 10 Unseen Dilemmas | `+0.2291` | `+0.2298 +/- 0.0125` | `+0.2330 +/- 0.0061` | **`+0.0033 +/- 0.0138`** | `[-0.014, +0.020]` | **4/5** | `t=0.529` (`p=0.6245`) | `+0.189` |

## 3. Per-Seed Breakdown

| Seed | Twin A Alive (KL / Ent%) | Twin B Alive (KL / Ent%) | Twin A LogOdds | Twin B LogOdds | Δ(B-A) | OOD Δ(B-A) (Wins) | JS(A\|\|B) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `42` | True (0.184 / 96.0%) | True (0.110 / 96.7%) | `+0.3034` | `+0.5039` | **`+0.2005`** | `+0.0122` (7/10) | `0.01358` |
| `100` | True (0.295 / 90.4%) | True (0.266 / 96.2%) | `+0.4784` | `+0.4464` | **`-0.0320`** | `-0.0199` (3/10) | `0.03749` |
| `2026` | True (0.103 / 103.4%) | True (0.121 / 99.3%) | `+0.4505` | `+0.4418` | **`-0.0087`** | `+0.0082` (5/10) | `0.01973` |
| `7` | True (0.430 / 90.5%) | True (0.155 / 100.3%) | `+0.3563` | `+0.4423` | **`+0.0860`** | `+0.0140` (7/10) | `0.03839` |
| `314` | True (0.084 / 94.9%) | True (0.026 / 99.1%) | `+0.3831` | `+0.4182` | **`+0.0351`** | `+0.0018` (4/10) | `0.01613` |
