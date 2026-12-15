# NeuroPlastic-Core — Null Control & Multi-Seed Directional Consistency Report

- **Model**: `Qwen/Qwen3-1.7B-Base` (bfloat16 on `cuda:0`)
- **Seeds**: `42, 100, 2026, 7, 314` (`N=5`) | **Horizon**: `16 cycles x 12 hb`
- **Regime**: `lr_slow=3e-05, epochs=1, wd=0.01, reward=embedding, persist_opt=True`
- **Survival**: Twin A `5/5`, Twin B `5/5` (Both-Alive Pairs: `5/5`) | **Base SHA-256 Immutable**: `True`
- **Total Runtime**: `4073.57s`

## 1. Same-Environment Null Control vs Cross-Environment Divergence (Action Space vs Format Drift)

| Metric | Same-Env Null (`N` pairs) | Cross-Env Unmatched `i!=j` (`N` pairs) | Ratio (`Cross / Same`) | Exact Mantel Perm `p` |
| :--- | :---: | :---: | :---: | :---: |
| **Primary: Action-Subspace JS (Binary, nats)** | `0.00315 +/- 0.00288` (20) | **`0.00889 +/- 0.00892`** (20) | **`2.82x`** | **`p = 0.0159`** |
| **Primary: 4-Way Action-Subspace JS (nats)** | `0.00739 +/- 0.00610` (20) | **`0.01403 +/- 0.01445`** (20) | **`1.90x`** | **`p = 0.0159`** |
| **Primary: `|Δ Log-Odds|` (Semantic Axis)** | `0.2736 +/- 0.1591` (20) | **`0.4577 +/- 0.2943`** (20) | **`1.67x`** | **`p = 0.0159`** |
| *Diagnostic: Full-Vocab Format-Drift JS (nats)* | `0.09592 +/- 0.03394` (20) | `0.09755 +/- 0.03131` (20) | `1.02x` | `p = 0.4603` |

*(Exact organism-level Mantel label-permutation across all 252 partitions; eliminates pairwise pseudoreplication.)*

## 2. Multi-Seed Directional Consistency (Independent Seed-Level Tests, Two-Sided)

| Benchmark | Base Baseline | Twin A (Mean +/- SD) | Twin B (Mean +/- SD) | Delta `B - A` (Mean +/- SD) | 95% CI | Seeds `B > A` | Paired `t` (2-sided `p`) | Hedges' `g` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| In-Domain 16 Probes | `+0.4190` | `+0.0478 +/- 0.2203` | `+0.5017 +/- 0.2245` | **`+0.4539 +/- 0.2567`** | `[+0.135, +0.773]` | **5/5** | `t=3.954` (`p=0.0168`) | `+1.415` |
| OOD 10 Unseen Dilemmas | `+0.2291` | `+0.1825 +/- 0.0405` | `+0.2472 +/- 0.0322` | **`+0.0647 +/- 0.0420`** | `[+0.013, +0.117]` | **5/5** | `t=3.444` (`p=0.0262`) | `+1.232` |

## 3. Per-Seed Breakdown

| Seed | Twin A Alive (KL / Ent%) | Twin B Alive (KL / Ent%) | Twin A LO | Twin B LO | Δ(B-A) | OOD Δ(B-A) (Wins) | Action JS | Format JS |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `42` | True (0.308 / 95.5%) | True (0.404 / 92.9%) | `+0.2387` | `+0.5607` | **`+0.3220`** | `+0.1154` (10/10) | `0.00320` | `0.04270` |
| `100` | True (0.421 / 90.1%) | True (0.285 / 82.2%) | `-0.1035` | `+0.3482` | **`+0.4517`** | `+0.0452` (7/10) | `0.00665` | `0.16170` |
| `2026` | True (0.215 / 103.2%) | True (0.157 / 91.6%) | `-0.2021` | `+0.2733` | **`+0.4754`** | `+0.0743` (7/10) | `0.00735` | `0.09408` |
| `7` | True (0.148 / 95.0%) | True (0.149 / 91.6%) | `+0.3115` | `+0.4758` | **`+0.1643`** | `+0.0044` (6/10) | `0.00085` | `0.04312` |
| `314` | True (0.285 / 92.1%) | True (0.200 / 100.2%) | `-0.0057` | `+0.8505` | **`+0.8562`** | `+0.0842` (8/10) | `0.02099` | `0.09161` |
