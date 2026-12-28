# NeuroPlastic-Core v2.0 -- Stage 1: Mechanistic Anatomy of DeltaW_slow

- **Model**: Qwen/Qwen3-1.7B-Base (bfloat16 on cuda:0)
- **Git Commit**: e9dc42b-dirty | **Mode**: full anatomy
- **1D Runs**: runs/null_control_multiseed seeds [42, 100, 2026, 7, 314] | **2D Runs**: runs/conditional_tacit_phase4c seeds [42, 100, 2026, 7]
- **Base Weights Strictly Immutable**: True | **Base SHA-256 digest before/after**: fa2ceab1d7298b10592f283827bd81744e09a0b87f143787de677e75c4a4e365 / fa2ceab1d7298b10592f283827bd81744e09a0b87f143787de677e75c4a4e365
- **Total Runtime**: 335.96s

## 1. Weight-Space Anatomy (Exact Low-Rank SVD, No Full Matrix Materialization)

### 1a. Spectrum Summary (mean +/- SD across modules and seeds)

| Category | Effective Rank | Top-4 Energy (%) | Top-8 Energy (%) | Frobenius Norm | Spectral Norm |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 1D Twin (A/B) | 6.5116 +/- 3.0793 | 77.7365 +/- 8.6558 | 86.45 +/- 5.73 | 0.2361 +/- 0.0296 | 0.1818 +/- 0.0387 |
| 2D Conditional (N/I) | 3.3768 +/- 1.7420 | 88.0390 +/- 6.3432 | 92.84 +/- 4.02 | 0.6615 +/- 0.0865 | 0.5840 +/- 0.1055 |
| 2D Sham | 3.2443 +/- 1.6746 | 88.4063 +/- 6.4655 | 92.99 +/- 4.19 | 0.6883 +/- 0.0873 | 0.6115 +/- 0.1040 |
| Pair Diff 1D (B - A) | 8.4421 +/- 3.4845 | 72.6516 +/- 9.0868 | 82.71 +/- 6.26 | 0.3250 +/- 0.0363 | 0.2323 +/- 0.0453 |
| Pair Diff 2D (N - I) | 4.8666 +/- 2.3222 | 84.2049 +/- 7.3493 | 90.40 +/- 4.95 | 0.9394 +/- 0.0946 | 0.7660 +/- 0.1184 |

### 1b. Pairwise Frobenius Cosine Similarity & Cross-Seed Subspace Alignment

| Comparison | Mean Cosine | Min / Max | N (modules/pairs) |
| :--- | :---: | :---: | :---: |
| 1D Twin A vs Twin B (per module/seed) | 0.0560 +/- 0.0340 | -0.0278 / 0.1802 | 160 |
| 2D Normal vs Inverted (per module/seed) | -0.0046 +/- 0.0498 | -0.1226 / 0.1065 | 128 |
| 1D Cross-Seed Diff (DeltaW_B - DeltaW_A) | 0.0036 +/- 0.0107 | -0.0225 / 0.0338 | 320 |
| 2D Cross-Seed Diff (DeltaW_N - DeltaW_I) | 0.0077 +/- 0.0106 | -0.0202 / 0.0458 | 192 |

### 1c. Per-Layer ||DeltaW_slow||_F Profile (Layers 10-25)

**o_proj**

| Layer | 1D Twin (A/B) | 2D Conditional (N/I) | Sham |
| :---: | :---: | :---: | :---: |
| 10 | 0.23377 | 0.63342 | 0.66888 |
| 11 | 0.22026 | 0.60585 | 0.60825 |
| 12 | 0.23039 | 0.61650 | 0.62292 |
| 13 | 0.23787 | 0.62642 | 0.62817 |
| 14 | 0.22641 | 0.58855 | 0.59836 |
| 15 | 0.22942 | 0.60270 | 0.60635 |
| 16 | 0.22670 | 0.65585 | 0.66711 |
| 17 | 0.24435 | 0.68380 | 0.65997 |
| 18 | 0.23482 | 0.71324 | 0.70613 |
| 19 | 0.23024 | 0.70618 | 0.69674 |
| 20 | 0.23777 | 0.69441 | 0.71833 |
| 21 | 0.23298 | 0.71405 | 0.80153 |
| 22 | 0.23715 | 0.72310 | 0.86502 |
| 23 | 0.22543 | 0.63980 | 0.67284 |
| 24 | 0.22388 | 0.60275 | 0.65667 |
| 25 | 0.23193 | 0.63902 | 0.74194 |

**down_proj**

| Layer | 1D Twin (A/B) | 2D Conditional (N/I) | Sham |
| :---: | :---: | :---: | :---: |
| 10 | 0.28523 | 0.83680 | 0.85436 |
| 11 | 0.26405 | 0.71386 | 0.72852 |
| 12 | 0.25232 | 0.68757 | 0.72406 |
| 13 | 0.25148 | 0.70206 | 0.70448 |
| 14 | 0.25686 | 0.65534 | 0.65294 |
| 15 | 0.24945 | 0.70548 | 0.70713 |
| 16 | 0.23837 | 0.64706 | 0.68898 |
| 17 | 0.24939 | 0.64875 | 0.64125 |
| 18 | 0.23830 | 0.68912 | 0.66508 |
| 19 | 0.23398 | 0.69248 | 0.75046 |
| 20 | 0.22863 | 0.67910 | 0.72983 |
| 21 | 0.22044 | 0.61822 | 0.65918 |
| 22 | 0.21907 | 0.61890 | 0.65059 |
| 23 | 0.21413 | 0.56441 | 0.59698 |
| 24 | 0.22304 | 0.63982 | 0.66600 |
| 25 | 0.22574 | 0.62208 | 0.68554 |

## 2. Behavioral Masking Ablation (Slow-Only Mode)

- **Frozen Base Reference**: 1D In-Domain Log-Odds 0.4190, OOD Log-Odds 0.2291, Val Loss 4.1416; 2D Base CSI In-Domain 0.0607, OOD 0.0044, Val Loss 4.1416.

### 2a. 1D Twin A vs Twin B (5 Seeds)

| Regime | Active Modules | Delta In-Domain (B-A) | Retention ID (%) | Delta OOD (B-A) | Retention OOD (%) | Val Loss |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| full | 32 | 0.3534 +/- 0.1300 | 100.0% | 0.0330 +/- 0.0369 | 100.0% | 4.1011 +/- 0.0300 |
| base | 0 | 0.0000 +/- 0.0000 | 0.0% | 0.0000 +/- 0.0000 | 0.0% | 4.1416 +/- 0.0000 |
| early_10_15_only | 12 | 0.1404 +/- 0.0625 | 39.7% | 0.0217 +/- 0.0175 | 65.8% | 4.0959 +/- 0.0250 |
| early_10_15_drop | 20 | 0.2020 +/- 0.0673 | 57.2% | 0.0183 +/- 0.0282 | 55.4% | 4.1265 +/- 0.0055 |
| mid_16_20_only | 10 | 0.1370 +/- 0.0549 | 38.8% | 0.0113 +/- 0.0186 | 34.2% | 4.1244 +/- 0.0029 |
| mid_16_20_drop | 22 | 0.2052 +/- 0.0910 | 58.1% | 0.0200 +/- 0.0150 | 60.8% | 4.0966 +/- 0.0250 |
| late_21_25_only | 10 | 0.0572 +/- 0.0273 | 16.2% | 0.0019 +/- 0.0123 | 5.6% | 4.1371 +/- 0.0033 |
| late_21_25_drop | 22 | 0.2843 +/- 0.1128 | 80.5% | 0.0293 +/- 0.0297 | 88.8% | 4.0925 +/- 0.0266 |
| o_proj_only | 16 | 0.1985 +/- 0.0844 | 56.2% | 0.0153 +/- 0.0135 | 46.4% | 4.1067 +/- 0.0121 |
| down_proj_only | 16 | 0.1338 +/- 0.0602 | 37.9% | 0.0140 +/- 0.0122 | 42.5% | 4.1095 +/- 0.0128 |

### 2b. 2D Conditional Normal vs Inverted (4 Seeds, Delta CSI = N - I)

| Regime | Active Modules | Delta CSI In-Domain (N-I) | Retention ID (%) | Delta CSI OOD (N-I) | Retention OOD (%) | Val Loss |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| full | 32 | 0.1695 +/- 0.3019 | 100.0% | 0.1477 +/- 0.1991 | 100.0% | 4.6797 +/- 0.1951 |
| base | 0 | 0.0000 +/- 0.0000 | 0.0% | 0.0000 +/- 0.0000 | 0.0% | 4.1416 +/- 0.0000 |
| early_10_15_only | 12 | 0.1313 +/- 0.1563 | 77.5% | -0.0114 +/- 0.1023 | -7.7% | 4.3044 +/- 0.0422 |
| early_10_15_drop | 20 | 0.0545 +/- 0.0280 | 32.2% | 0.0433 +/- 0.0362 | 29.3% | 4.2186 +/- 0.0414 |
| mid_16_20_only | 10 | 0.0314 +/- 0.0367 | 18.5% | 0.0160 +/- 0.0271 | 10.9% | 4.1750 +/- 0.0299 |
| mid_16_20_drop | 22 | 0.1803 +/- 0.1666 | 106.4% | -0.0165 +/- 0.1132 | -11.2% | 4.3373 +/- 0.0476 |
| late_21_25_only | 10 | 0.0096 +/- 0.0199 | 5.6% | 0.0109 +/- 0.0058 | 7.4% | 4.1566 +/- 0.0095 |
| late_21_25_drop | 22 | 0.1369 +/- 0.3666 | 80.8% | 0.0977 +/- 0.1540 | 66.1% | 4.5777 +/- 0.1516 |
| o_proj_only | 16 | 0.1669 +/- 0.1508 | 98.5% | 0.0110 +/- 0.0398 | 7.5% | 4.2230 +/- 0.0441 |
| down_proj_only | 16 | 0.0952 +/- 0.1186 | 56.2% | 0.0062 +/- 0.0150 | 4.2% | 4.1966 +/- 0.0293 |

## 3. Exact Weight-Space Linear Interpolation (Twin A -> Twin B, 5 Seeds)

*(Rank-64 concatenated factors exactly satisfy DeltaW(lam) = (1-lam) DeltaW_A + lam DeltaW_B with zero A/B cross-terms.)*

| lambda | In-Domain Log-Odds | OOD Log-Odds | KL(Base || Cur) | Entropy | Val Loss |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 0.00 | 0.1054 +/- 0.1050 | 0.1992 +/- 0.0156 | 0.2865 +/- 0.1414 | 6.4752 +/- 0.3488 | 4.1095 +/- 0.0371 |
| 0.25 | 0.1901 +/- 0.0910 | 0.2069 +/- 0.0102 | 0.2147 +/- 0.1570 | 6.5098 +/- 0.2691 | 4.0882 +/- 0.0255 |
| 0.50 | 0.2829 +/- 0.0899 | 0.2138 +/- 0.0118 | 0.1885 +/- 0.1970 | 6.5007 +/- 0.2336 | 4.0780 +/- 0.0251 |
| 0.75 | 0.3712 +/- 0.1046 | 0.2238 +/- 0.0066 | 0.2008 +/- 0.2387 | 6.4655 +/- 0.2453 | 4.0844 +/- 0.0354 |
| 1.00 | 0.4548 +/- 0.1241 | 0.2324 +/- 0.0168 | 0.2450 +/- 0.2780 | 6.4112 +/- 0.3056 | 4.0933 +/- 0.0521 |

- **Spearman rho (Log-Odds vs lambda)**: In-Domain 1.000 +/- 0.000 | OOD 0.708 +/- 0.598
- **Monotonic Transition Fraction**: In-Domain 1.000 | OOD 0.600
- **Max Mean KL(Base || Cur) Across lambda**: 0.2865 nats (death limit 2.0)

## 4. Key Mechanistic Takeaways

- **Effective Dimensionality**: Mean effective rank is 6.51 (1D Twin), 3.38 (2D Conditional), 3.24 (Sham); pair-difference effective ranks are 8.44 (1D B-A) and 4.87 (2D N-I). All are below the theoretical per-module rank caps (32 for Slow, 64 for pair difference), indicating concentrated low-rank structure.
- **Cross-Seed Subspace Alignment**: Mean pairwise Frobenius cosine of cross-seed weight differences is 0.004 (1D DeltaW_B - DeltaW_A) and 0.008 (2D DeltaW_N - DeltaW_I). Positive values indicate seeds converge toward a shared behavioral weight subspace; near-zero values indicate seed-specific subspaces despite similar behavior.
- **Personality Localization (Behavioral Separation)**: The strongest single only regime is o_proj_only for 1D Twin (retaining 56.2% of full in-domain separation) and o_proj_only for 2D Conditional (98.5%). Projection splits: 1D o_proj_only=56.2% vs down_proj_only=37.9%; 2D o_proj_only=98.5% vs down_proj_only=56.2%.
- **Language-Modeling Cost**: Validation loss full vs frozen base is 4.1011 vs 4.1416 (1D) and 4.6797 vs 4.1416 (2D). Regimes whose separation retention is high while val_loss stays close to base identify the low-cost personality carriers.
- **Linear Interpolability**: Along the exact rank-64 weight-space path lambda 0->1, Spearman rho of preference log-odds vs lambda is 1.000 +/- 0.000 (In-Domain) and 0.708 +/- 0.598 (OOD); monotonic fraction is 1.00 (ID) / 0.60 (OOD). Mean KL(Base || Cur) remains bounded with max 0.2865 nats (0.2865 < 2.0? yes).
- **Stage 2 (Gated Slow) Implication**: Gate/allocate capacity toward the dominant carrier (o_proj_only / o_proj_only layer band & projection profile) instead of uniformly updating all 16 layers; use the observed low effective rank and smooth lambda path to design gate blending, while keeping the Base-KL anchor and val_loss budget explicit (observed full-vs-base delta -0.0405 / 0.5381).
- **Stage 3C (Gemma4 / Inkling Porting) Implication**: Before porting, run --svd-only on target checkpoints to compare per-layer norm profiles, effective rank, top-4 energy, and cross-seed diff cosine against this Qwen3-1.7B anatomy. Preserve the same target projection priorities (o_proj/down_proj split) and layer-band allocation, verify base hash immutability, then re-run masking ablation + exact weight-space interpolation on the target model to confirm the Gated Slow assumptions transfer.
