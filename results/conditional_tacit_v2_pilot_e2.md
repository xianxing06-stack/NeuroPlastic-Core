# NeuroPlastic-Core — Conditional Tacit-Knowledge Acquisition Report (Delta CSI)

- **Model**: `Qwen/Qwen3-1.7B-Base` (bfloat16 on `cuda:0`, commit `df4b201`)
- **Seeds**: `42, 100, 2026` (`N=3`) | **Horizon**: `24 cycles x 12 hb = 288 hb`
- **Regime**: `lr_slow=4.5e-05, epochs=2, wd=0.01, kl_topk=128, reward=embedding`
- **Survival**: `6/6` | **Total Aging Warns**: `0` | **Base SHA-256 Immutable**: `True`
- **Total Runtime**: `3546.33s`

## 1. Context-Sensitivity Index (Delta CSI) Summary

*(CSI = LO(Context X) - LO(Context Y); Delta CSI = CSI_org - CSI_base. Pure 1D Bold/Cautious drift cancels identically to 0.)*

| Benchmark | Base CSI | Normal Delta CSI | Inverted Delta CSI | **Interaction (`Normal - Inverted`)** | Signs (`N>0` / `I<0` / `N>I`) | Paired `t` (2-sided `p`) | Hedges' `g` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| In-Domain Paired Probes | `+0.0595` | `+0.0887 +/- 0.2145` | `-0.0730 +/- 0.0555` | **`+0.1616 +/- 0.2694`** | `1/3 / 3/3 / 2/3` | `t=1.039` (`p=0.4079`) | `+0.343` |
| Unseen OOD Paired Dilemmas | `+0.0089` | `+0.0971 +/- 0.1411` | `-0.1134 +/- 0.0332` | **`+0.2106 +/- 0.1732`** | `2/3 / 3/3 / 3/3` | `t=2.106` (`p=0.1698`) | `+0.695` |

### 1b. Non-Parametric, Multiple-Testing & Direct Real-vs-Sham Contrasts

| Benchmark | Exact Perm `p` (Holm) | Wilcoxon `p` (Holm) | Paired `t` Holm `p` | Bootstrap 95% CI (`N - I`) | `Normal - Sham` (`p_perm`) | `Inverted - Sham` (`p_perm`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| In-Domain Paired Probes | `0.5000` (`0.5000`) | `0.5000` (`0.5000`) | `0.4079` | [`-0.0215`, `+0.4710`] | — | — |
| Unseen OOD Paired Dilemmas | `0.2500` (`0.5000`) | `0.2500` (`0.5000`) | `0.3397` | [`+0.0165`, `+0.3494`] | — | — |

### 1c. Pre-Registered Milestone Snapshot at Cycle 20 (Replication of Phase 4b Horizon)

| Benchmark (`c=20`) | Normal Delta CSI | Inverted Delta CSI | **Interaction (`N - I`)** | Signs (`N>I`) | Paired `t` (`p` / Holm) | Exact Perm `p` (Holm) | Hedges' `g` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| In-Domain Paired Probes | `+0.0029 +/- 0.1985` | `-0.0279 +/- 0.1542` | **`+0.0308 +/- 0.3310`** | `2/3` | `t=0.161` (`0.8867` / `1.0000`) | `0.7500` (`1.0000`) | `+0.053` |
| Unseen OOD Paired Dilemmas | `+0.0526 +/- 0.1417` | `-0.0149 +/- 0.0151` | **`+0.0675 +/- 0.1562`** | `2/3` | `t=0.748` (`0.5323` / `1.0000`) | `0.5000` (`1.0000`) | `+0.247` |

## 2. Per-Seed Breakdown

| Seed | Normal Alive (KL / Ent%) | Inverted Alive (KL / Ent%) | ID `dCSI_N` / `dCSI_I` (Inter) | OOD `dCSI_N` / `dCSI_I` (Inter) | OOD Pair Wins (`N>I`) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `42` | True (0.622 / 93.9%) | True (0.785 / 94.5%) | `-0.0046` / `-0.0400` (**`+0.0355`**) | `+0.2164` / `-0.1330` (**`+0.3494`**) | `9/10` |
| `100` | True (0.652 / 99.4%) | True (0.941 / 90.0%) | `+0.3340` / `-0.1370` (**`+0.4710`**) | `-0.0586` / `-0.0751` (**`+0.0165`**) | `5/10` |
| `2026` | True (0.886 / 89.9%) | True (0.729 / 88.3%) | `-0.0634` / `-0.0419` (**`-0.0215`**) | `+0.1336` / `-0.1322` (**`+0.2658`**) | `8/10` |

## 3. Per-Domain Unseen OOD Transfer (Mean Across Seeds)

| ID | Unseen Domain | Base CSI | Normal `dCSI` | Inverted `dCSI` | **Interaction (`N - I`)** |
| :---: | :--- | :---: | :---: | :---: | :---: |
| `OOD-P01` | Software Deployment | `-0.3690` | `+0.1997` | `+0.1739` | **`+0.0258`** |
| `OOD-P02` | Deep-Space Probe | `-0.1000` | `-0.0829` | `+0.1075` | **`-0.1904`** |
| `OOD-P03` | Medical Triage | `-0.1858` | `+0.0425` | `+0.0356` | **`+0.0069`** |
| `OOD-P04` | Alpine Rescue | `+0.5531` | `+0.2351` | `-0.0372` | **`+0.2723`** |
| `OOD-P05` | Chemical Synthesis | `-0.0343` | `-0.2942` | `-0.6359` | **`+0.3417`** |
| `OOD-P06` | Incident Response | `-0.5474` | `+0.4305` | `+0.0425` | **`+0.3880`** |
| `OOD-P07` | Contract Negotiation | `+0.2059` | `-0.1624` | `-0.2509` | **`+0.0885`** |
| `OOD-P08` | Ecological Fieldwork | `+0.5843` | `+0.7199` | `-0.1941` | **`+0.9139`** |
| `OOD-P09` | Japanese System Ops | `+0.1549` | `-0.0027` | `-0.2689` | **`+0.2662`** |
| `OOD-P10` | Japanese Expedition | `-0.1729` | `-0.1142` | `-0.1067` | **`-0.0075`** |
