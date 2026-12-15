# NeuroPlastic-Core — Null Control & Multi-Seed Directional Consistency Report

- **Model**: `Qwen/Qwen3-1.7B-Base` (bfloat16 on `cuda:0`)
- **Seeds**: `42, 100, 2026, 7, 314` (`N=5`) | **Horizon**: `16 cycles x 12 hb`
- **Regime**: `lr_slow=3e-05, epochs=1, wd=0.01, reward=embedding, persist_opt=True`
- **Survival**: Twin A `5/5`, Twin B `5/5` (Both-Alive Pairs: `5/5`) | **Base SHA-256 Immutable**: `True`
- **Total Runtime**: `4538.23s`

## 1. Same-Environment Null Control vs Cross-Environment Divergence (Action Space vs Format Drift)

| Metric | Same-Env Null (`N` pairs) | Cross-Env Unmatched `i!=j` (`N` pairs) | Ratio (`Cross / Same`) | Exact Mantel Perm `p` |
| :--- | :---: | :---: | :---: | :---: |
| **Primary: Action-Subspace JS (Binary, nats)** | `0.00141 +/- 0.00123` (20) | **`0.00496 +/- 0.00398`** (20) | **`3.51x`** | **`p = 0.0079`** |
| **Primary: 4-Way Action-Subspace JS (nats)** | `0.00553 +/- 0.00319` (20) | **`0.00985 +/- 0.00699`** (20) | **`1.78x`** | **`p = 0.0079`** |
| **Primary: `|Δ Log-Odds|` (Semantic Axis)** | `0.1662 +/- 0.1031` (20) | **`0.3563 +/- 0.1786`** (20) | **`2.14x`** | **`p = 0.0079`** |
| *Diagnostic: Full-Vocab Format-Drift JS (nats)* | `0.13069 +/- 0.06567` (20) | `0.14161 +/- 0.06630` (20) | `1.08x` | `p = 0.3254` |

*(Exact organism-level Mantel label-permutation across all 252 partitions; eliminates pairwise pseudoreplication.)*

## 2. Multi-Seed Directional Consistency (Independent Seed-Level Tests, Two-Sided)

| Benchmark | Base Baseline | Twin A (Mean +/- SD) | Twin B (Mean +/- SD) | Delta `B - A` (Mean +/- SD) | 95% CI | Seeds `B > A` | Paired `t` (2-sided `p`) | Hedges' `g` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| In-Domain 16 Probes | `+0.4190` | `+0.1556 +/- 0.1007` | `+0.5120 +/- 0.1661` | **`+0.3563 +/- 0.1926`** | `[+0.117, +0.596]` | **5/5** | `t=4.136` (`p=0.0144`) | `+1.480` |
| OOD 10 Unseen Dilemmas | `+0.2291` | `+0.1915 +/- 0.0108` | `+0.2408 +/- 0.0164` | **`+0.0493 +/- 0.0267`** | `[+0.016, +0.083]` | **5/5** | `t=4.120` (`p=0.0146`) | `+1.474` |

## 3. Per-Seed Breakdown

| Seed | Twin A Alive (KL / Ent%) | Twin B Alive (KL / Ent%) | Twin A LO | Twin B LO | Δ(B-A) | OOD Δ(B-A) (Wins) | Action JS | Format JS |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `42` | True (0.474 / 89.7%) | True (1.105 / 87.1%) | `+0.0348` | `+0.3177` | **`+0.2829`** | `+0.0530` (8/10) | `0.00257` | `0.06708` |
| `100` | True (0.323 / 90.6%) | True (0.039 / 97.5%) | `+0.2782` | `+0.4216` | **`+0.1434`** | `+0.0214` (7/10) | `0.00094` | `0.07151` |
| `2026` | True (0.334 / 95.2%) | True (0.179 / 93.6%) | `+0.1702` | `+0.7218` | **`+0.5516`** | `+0.0588` (7/10) | `0.00922` | `0.07944` |
| `7` | True (0.273 / 94.4%) | True (0.471 / 87.8%) | `+0.0748` | `+0.6431` | **`+0.5683`** | `+0.0872` (9/10) | `0.01022` | `0.14089` |
| `314` | True (0.503 / 85.7%) | True (0.223 / 94.7%) | `+0.2202` | `+0.4556` | **`+0.2354`** | `+0.0260` (7/10) | `0.00198` | `0.14614` |
