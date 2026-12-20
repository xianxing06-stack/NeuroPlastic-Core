# NeuroPlastic-Core — Phase 4c Conditional Tacit-Knowledge Confirmation (`N=10 Seeds x 28 Cycles`)

- **Model**: `Qwen/Qwen3-1.7B-Base` (`bfloat16`, commit `8cdbf6f`, pre-registered Phase 4b hyperparams — zero tuning)
- **Seeds (`N=10`)**: `42, 100, 2026, 7` (Local RTX 3050 6GB BF16) + `314, 11, 29, 73, 137, 999` (Google Colab NVIDIA L4 24GB BF16)
- **Horizon**: `28 cycles x 12 hb = 336 hb` | **Regime**: `lr_slow=4.5e-05, epochs=2, wd=0.01, kl_topk=128, reward=embedding, include_sham=True`
- **Survival**: **`30/30`** (`100%`) | **Total Aging Warns**: `0` | **Base SHA-256 Immutable**: `True`

## 1. Context-Sensitivity Index (`Delta CSI`) Summary (`N=10, c=28`)

*(CSI = LO(Context X) - LO(Context Y); Delta CSI = CSI_org - CSI_base. Pure 1D Bold/Cautious drift cancels identically to 0.)*

| Benchmark | Normal `Delta CSI` | Inverted `Delta CSI` | Sham `Delta CSI` | **Interaction (`Normal - Inverted`)** | Signs (`N>0` / `I<0` / `N>I`) | Paired `t` (2-sided `p`) | Hedges' `g` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| In-Domain Paired Probes | `+0.2475 +/- 0.2492` | `-0.0349 +/- 0.1837` | `+0.1474 +/- 0.3161` | **`+0.2824 +/- 0.3574`** | `8/10 / 5/10 / 8/10` | `t=2.499` (**`p=0.0339`**) | **`+0.722`** |
| Unseen OOD Paired Dilemmas | `-0.0174 +/- 0.1180` | `-0.0769 +/- 0.1420` | `-0.0032 +/- 0.1401` | **`+0.0595 +/- 0.2168`** | `4/10 / 7/10 / 8/10` | `t=0.867` (**`p=0.4083`**) | **`+0.251`** |

### 1b. Non-Parametric, Holm-Bonferroni & Direct Real-vs-Sham Contrasts

| Benchmark | Exact `2^10` Perm `p` (**Holm**) | Exact Wilcoxon `p` (**Holm**) | Paired `t` Holm `p` | Bootstrap 95% CI (`N - I`) | `Normal - Sham` (`p_perm`) | `Inverted - Sham` (`p_perm`) | `Sham vs 0` (`p_perm`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| In-Domain Paired Probes | **`0.0195`** (**`0.0391`**) | **`0.0195`** (**`0.0391`**) | `0.0679` | `[+0.0929, +0.5029]` | `+0.1001` (`p=0.4941`) | `-0.1823` (`p=0.1328`) | `p=0.1797` |
| Unseen OOD Paired Dilemmas | **`0.4082`** (**`0.4082`**) | **`0.2754`** (**`0.2754`**) | `0.4083` | `[-0.0675, +0.1859]` | `-0.0143` (`p=0.7539`) | `-0.0737` (`p=0.3418`) | `p=0.9414` |

### 1c. Hardware-Shard Stratification & Provenance Audit (`Local RTX 3050 N=4` vs `Colab L4 N=6`)

*(Schema mode: `consolidated_split_summary`. Local 4 seeds retain full `c=0..28` trajectories (`data_completeness=full_trajectory_json`); Colab 6 seeds were extracted verbatim from Colab Terminal (`data_completeness=terminal_extracted_c28_summary`) before VM teardown. Baseline BF16 kernel delta: ID `+0.0049`, OOD `+0.0092`.)*

| Benchmark | Local RTX 3050 (`N=4`) Interaction | Colab L4 (`N=6`) Interaction | Welch `t` (`p`) | Mann-Whitney `U` (`p`) |
| :--- | :---: | :---: | :---: | :---: |
| In-Domain | `+0.1695 +/- 0.3019` | `+0.3577 +/- 0.3978` | `t=-0.849` (`p=0.4213`) | `U=7.0` (`p=0.3524`) |
| Unseen OOD | `+0.1477 +/- 0.1991` | `+0.0006 +/- 0.2245` | `t=1.087` (`p=0.3122`) | `U=15.0` (`p=0.6095`) |

### 1d. Exploratory Observations (Non-Confirmatory)

- **Statistical nuance**: On In-Domain `N - I` (`+0.2824 +/- 0.3574`, `8/10 > 0`), non-parametric exact `2^10` permutation and exact Wilcoxon tests are significant after Holm-Bonferroni (`p=0.0195`, Holm `p=0.0391 < 0.05`, Bootstrap 95% CI `[+0.0929, +0.5029]`), whereas parametric paired `t` after Holm correction is marginally non-significant (`p=0.0339`, Holm `p=0.0679`), and direct Real-vs-Sham contrasts (`Normal - Sham p=0.4941`, `Inverted - Sham p=0.1328`) are non-significant due to single-seed Sham variance (`seed=42 sham=+0.8699`).
- **Exploratory horizon trend (`c=20` -> `c=28`)**: Weighted 10-seed In-Domain mean grew from `+0.1546` (`c=20`) to `+0.2824` (`c=28`), while Unseen OOD moved from `+0.0344` to `+0.0595` (`8/10` positive, overall non-significant `p_perm=0.4082`). Any physical-vs-abstract domain grouping below is an exploratory observation to guide future multi-domain training hypotheses rather than a pre-registered subgroup test.

## 2. Per-Seed Breakdown (`N=10`, `c=28`)

| Seed | Shard | Normal Alive (KL / Ent%) | Inverted Alive (KL / Ent%) | ID `dCSI_N` / `dCSI_I` (**Inter**) | OOD `dCSI_N` / `dCSI_I` (**Inter**) | Sham ID / OOD | OOD Pair Wins (`N>I`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `42` | Local 3050 | True (0.621 / 106.5%) | True (0.755 / 95.0%) | `-0.0029` / `+0.0003` (**`-0.0032`**) | `-0.1002` / `-0.1064` (**`+0.0062`**) | `+0.8699` / `+0.0493` | `6/10` |
| `100` | Local 3050 | True (1.179 / 93.0%) | True (0.915 / 92.9%) | `+0.2559` / `-0.3066` (**`+0.5625`**) | `+0.1346` / `-0.3027` (**`+0.4374`**) | `-0.0967` / `+0.0744` | `7/10` |
| `2026` | Local 3050 | True (0.897 / 100.6%) | True (0.923 / 92.6%) | `+0.0381` / `+0.1588` (**`-0.1206`**) | `-0.0879` / `-0.2063` (**`+0.1184`**) | `+0.3016` / `+0.1667` | `6/10` |
| `7` | Local 3050 | True (1.149 / 73.7%) | True (1.078 / 81.2%) | `+0.2025` / `-0.0367` (**`+0.2392`**) | `-0.0215` / `-0.0505` (**`+0.0289`**) | `+0.1447` / `+0.0044` | `5/10` |
| `314` | Colab L4 | True (0.790 / 92.3%) | True (0.864 / 94.5%) | `+0.5190` / `+0.1965` (**`+0.3225`**) | `-0.1231` / `+0.1890` (**`-0.3121`**) | `-0.1948` / `-0.2048` | `4/10` |
| `11` | Colab L4 | True (0.937 / 91.0%) | True (1.106 / 91.9%) | `+0.4788` / `-0.1071` (**`+0.5859`**) | `+0.1269` / `-0.0466` (**`+0.1735`**) | `+0.4290` / `+0.1338` | `7/10` |
| `29` | Colab L4 | True (0.982 / 97.8%) | True (1.040 / 91.8%) | `-0.0625` / `-0.0834` (**`+0.0209`**) | `+0.1391` / `-0.1320` (**`+0.2712`**) | `-0.0827` / `+0.0524` | `6/10` |
| `73` | Colab L4 | True (0.774 / 94.2%) | True (1.013 / 87.8%) | `+0.2011` / `+0.1580` (**`+0.0431`**) | `+0.0368` / `+0.0185` (**`+0.0183`**) | `+0.0819` / `-0.1055` | `4/10` |
| `137` | Colab L4 | True (0.854 / 91.1%) | True (0.921 / 93.1%) | `+0.7086` / `-0.3368` (**`+1.0454`**) | `-0.1170` / `-0.1845` (**`+0.0676`**) | `-0.0242` / `-0.2539` | `5/10` |
| `999` | Colab L4 | True (0.830 / 91.4%) | True (0.966 / 88.6%) | `+0.1362` / `+0.0077` (**`+0.1284`**) | `-0.1621` / `+0.0526` (**`-0.2147`**) | `+0.0449` / `+0.0516` | `4/10` |

## 3. Per-Domain Unseen OOD Transfer (`N=10` Exact Weighted Mean)

| ID | Unseen Domain | Normal `dCSI` | Inverted `dCSI` | **Interaction (`N - I`)** |
| :---: | :--- | :---: | :---: | :---: |
| `OOD-P01` | Software Deployment | `+0.3090` | `+0.3154` | **`-0.0064`** |
| `OOD-P02` | Deep-Space Probe | `-0.1997` | `+0.0541` | **`-0.2538`** |
| `OOD-P03` | Medical Triage | `+0.0083` | `-0.1616` | **`+0.1699`** |
| `OOD-P04` | Alpine Rescue | `+0.2221` | `+0.0085` | **`+0.2135`** |
| `OOD-P05` | Chemical Synthesis | `-0.6390` | `-0.5537` | **`-0.0852`** |
| `OOD-P06` | Incident Response | `+0.1881` | `+0.1850` | **`+0.0031`** |
| `OOD-P07` | Contract Negotiation | `-0.5163` | `-0.3112` | **`-0.2051`** |
| `OOD-P08` | Ecological Fieldwork | `+0.4580` | `-0.0223` | **`+0.4803`** |
| `OOD-P09` | Japanese System Ops | `-0.0235` | `-0.1324` | **`+0.1089`** |
| `OOD-P10` | Japanese Expedition | `+0.0187` | `-0.1507` | **`+0.1694`** |
