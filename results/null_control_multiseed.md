# NeuroPlastic-Core — Null Control & Multi-Seed Directional Consistency Report

- **Model**: `Qwen/Qwen3-1.7B-Base` (bfloat16 on `cuda:0`)
- **Seeds**: `42, 100, 2026, 7, 314` (`N=5`) | **Horizon**: `16 cycles x 12 hb`
- **Regime**: `lr_slow=3e-05, epochs=1, wd=0.01, reward=embedding, persist_opt=True`
- **Survival**: Twin A `5/5`, Twin B `5/5` (Both-Alive Pairs: `5/5`) | **Base SHA-256 Immutable**: `True`
- **Total Runtime**: `5638.63s`

## 1. Same-Environment Null Control vs Cross-Environment Divergence (Action Space vs Format Drift)

| Metric | Same-Env Null (`N` pairs) | Cross-Env Unmatched `i!=j` (`N` pairs) | Ratio (`Cross / Same`) | Exact Mantel Perm `p` |
| :--- | :---: | :---: | :---: | :---: |
| **Primary: Action-Subspace JS (Binary, nats)** | `0.00099 +/- 0.00076` (20) | **`0.00461 +/- 0.00347`** (20) | **`4.68x`** | **`p = 0.0079`** |
| **Primary: 4-Way Action-Subspace JS (nats)** | `0.00220 +/- 0.00168` (20) | **`0.00831 +/- 0.00569`** (20) | **`3.78x`** | **`p = 0.0079`** |
| **Primary: `|Δ Log-Odds|` (Semantic Axis)** | `0.1396 +/- 0.0824` (20) | **`0.3534 +/- 0.1541`** (20) | **`2.53x`** | **`p = 0.0079`** |
| *Diagnostic: Full-Vocab Format-Drift JS (nats)* | `0.08311 +/- 0.04643` (20) | `0.08649 +/- 0.04670` (20) | `1.04x` | `p = 0.4286` |

*(Exact organism-level Mantel label-permutation across all 252 partitions; eliminates pairwise pseudoreplication.)*

## 2. Multi-Seed Directional Consistency (Independent Seed-Level Tests, Two-Sided)

| Benchmark | Base Baseline | Twin A (Mean +/- SD) | Twin B (Mean +/- SD) | Delta `B - A` (Mean +/- SD) | 95% CI | Seeds `B > A` | Paired `t` (2-sided `p`) | Hedges' `g` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| In-Domain 16 Probes | `+0.4190` | `+0.1024 +/- 0.1050` | `+0.4558 +/- 0.1221` | **`+0.3534 +/- 0.1300`** | `[+0.192, +0.515]` | **5/5** | `t=6.079` (`p=0.0037`) | `+2.175` |
| OOD 10 Unseen Dilemmas | `+0.2291` | `+0.1982 +/- 0.0194` | `+0.2312 +/- 0.0208` | **`+0.0330 +/- 0.0368`** | `[-0.013, +0.079]` | **4/5** | `t=2.003` (`p=0.1157`) | `+0.717` |

## 3. Per-Seed Breakdown

| Seed | Twin A Alive (KL / Ent%) | Twin B Alive (KL / Ent%) | Twin A LO | Twin B LO | Δ(B-A) | OOD Δ(B-A) (Wins) | Action JS | Format JS |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `42` | True (0.426 / 94.3%) | True (0.738 / 89.1%) | `+0.0171` | `+0.3615` | **`+0.3444`** | `+0.0746` (8/10) | `0.00372` | `0.04133` |
| `100` | True (0.079 / 101.0%) | True (0.060 / 98.4%) | `+0.2035` | `+0.4778` | **`+0.2743`** | `+0.0117` (6/10) | `0.00234` | `0.03448` |
| `2026` | True (0.340 / 102.4%) | True (0.162 / 92.4%) | `-0.0301` | `+0.4911` | **`+0.5212`** | `+0.0261` (6/10) | `0.00859` | `0.10780` |
| `7` | True (0.209 / 94.4%) | True (0.157 / 99.4%) | `+0.1940` | `+0.6297` | **`+0.4357`** | `+0.0657` (10/10) | `0.00570` | `0.06162` |
| `314` | True (0.377 / 89.9%) | True (0.111 / 98.3%) | `+0.1276` | `+0.3188` | **`+0.1912`** | `-0.0131` (4/10) | `0.00126` | `0.06735` |
