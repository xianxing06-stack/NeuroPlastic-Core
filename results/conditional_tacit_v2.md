# NeuroPlastic-Core — Conditional Tacit-Knowledge Acquisition Report (Delta CSI)

- **Model**: `Qwen/Qwen3-1.7B-Base` (bfloat16 on `cuda:0 (Local RTX 3050 4 seeds + Colab NVIDIA L4 6 seeds)`, commit `7b81cad`)
- **Seeds**: `42, 100, 2026, 7, 314, 11, 29, 73, 137, 999` (`N=10`) | **Horizon**: `28 cycles x 12 hb = 336 hb`
- **Regime**: `lr_slow=4.5e-05, epochs=2, wd=0.01, kl_topk=128, reward=embedding`
- **Survival**: `30/30` | **Total Aging Warns**: `0` | **Base SHA-256 Immutable**: `True`
- **Total Runtime**: `23951.28s`

## 1. Context-Sensitivity Index (Delta CSI) Summary

*(CSI = LO(Context X) - LO(Context Y); Delta CSI = CSI_org - CSI_base. Pure 1D Bold/Cautious drift cancels identically to 0.)*

| Benchmark | Base CSI | Normal Delta CSI | Inverted Delta CSI | Sham Delta CSI | **Interaction (`Normal - Inverted`)** | Signs (`N>0` / `I<0` / `N>I`) | Paired `t` (2-sided `p`) | Hedges' `g` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| In-Domain Paired Probes | `+0.0600` | `+0.1331 +/- 0.2365` | `+0.1524 +/- 0.1645` | `+0.1086 +/- 0.1806` | **`-0.0193 +/- 0.2540`** | `6/10 / 1/10 / 4/10` | `t=-0.240` (`p=0.8158`) | `-0.069` |
| Unseen OOD Paired Dilemmas | `+0.0071` | `+0.0386 +/- 0.0470` | `-0.0382 +/- 0.1084` | `-0.0561 +/- 0.0975` | **`+0.0767 +/- 0.1033`** | `7/10 / 7/10 / 7/10` | `t=2.350` (`p=0.0433`) | `+0.679` |

### 1b. Non-Parametric, Multiple-Testing & Direct Real-vs-Sham Contrasts

| Benchmark | Exact Perm `p` (Holm) | Wilcoxon `p` (Holm) | Paired `t` Holm `p` | Bootstrap 95% CI (`N - I`) | `Normal - Sham` (`p_perm`) | `Inverted - Sham` (`p_perm`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| In-Domain Paired Probes | `0.8027` (`0.8027`) | `0.6250` (`0.6250`) | `0.8158` | [`-0.1626`, `+0.1321`] | `+0.0245` (`p=0.8398`) | `+0.0438` (`p=0.6582`) |
| Unseen OOD Paired Dilemmas | `0.0469` (`0.0938`) | `0.0645` (`0.1289`) | `0.0866` | [`+0.0129`, `+0.1331`] | `+0.0946` (`p=0.0273`) | `+0.0179` (`p=0.7246`) |

### 1c. Pre-Registered Milestone Snapshot at Cycle 20 (Replication of Phase 4b Horizon)

| Benchmark (`c=20`) | Normal Delta CSI | Inverted Delta CSI | **Interaction (`N - I`)** | Signs (`N>I`) | Paired `t` (`p` / Holm) | Exact Perm `p` (Holm) | Hedges' `g` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| In-Domain Paired Probes | `+0.1192 +/- 0.1538` | `+0.0295 +/- 0.1203` | **`+0.0897 +/- 0.1405`** | `8/10` | `t=2.019` (`0.0743` / `0.1486`) | `0.0781` (`0.1562`) | `+0.584` |
| Unseen OOD Paired Dilemmas | `+0.0355 +/- 0.0496` | `+0.0290 +/- 0.1031` | **`+0.0065 +/- 0.1001`** | `6/10` | `t=0.205` (`0.8421` / `0.8421`) | `0.8359` (`0.8359`) | `+0.059` |

## 2. Per-Seed Breakdown

| Seed | Normal Alive (KL / Ent%) | Inverted Alive (KL / Ent%) | ID `dCSI_N` / `dCSI_I` (Inter) | OOD `dCSI_N` / `dCSI_I` (Inter) | OOD Pair Wins (`N>I`) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `42` | True (0.484 / 93.3%) | True (0.875 / 98.5%) | `-0.1220` / `+0.2730` (**`-0.3950`**) | `+0.0567` / `-0.0310` (**`+0.0877`**) | `8/10` |
| `100` | True (0.689 / 81.2%) | True (0.750 / 88.9%) | `-0.0634` / `+0.1077` (**`-0.1711`**) | `-0.0029` / `-0.1666` (**`+0.1637`**) | `8/10` |
| `2026` | True (0.715 / 91.5%) | True (0.699 / 90.6%) | `+0.2269` / `+0.1531` (**`+0.0738`**) | `+0.1467` / `-0.0614` (**`+0.2082`**) | `8/10` |
| `7` | True (0.861 / 93.6%) | True (0.811 / 89.0%) | `-0.1165` / `+0.0558` (**`-0.1724`**) | `-0.0109` / `-0.1821` (**`+0.1712`**) | `6/10` |
| `314` | True (0.675 / 96.2%) | True (0.865 / 93.1%) | `+0.2008` / `+0.0436` (**`+0.1573`**) | `+0.0728` / `+0.1901` (**`-0.1173`**) | `5/10` |
| `11` | True (0.726 / 97.7%) | True (0.813 / 89.3%) | `+0.3172` / `+0.5440` (**`-0.2268`**) | `+0.0494` / `-0.0375` (**`+0.0869`**) | `6/10` |
| `29` | True (0.828 / 92.1%) | True (0.890 / 96.0%) | `+0.1310` / `+0.2138` (**`-0.0828`**) | `+0.0298` / `-0.0985` (**`+0.1283`**) | `7/10` |
| `73` | True (0.863 / 90.0%) | True (0.770 / 100.7%) | `-0.1459` / `-0.0381` (**`-0.1078`**) | `+0.0239` / `-0.0678` (**`+0.0918`**) | `6/10` |
| `137` | True (0.832 / 92.8%) | True (0.941 / 90.2%) | `+0.3840` / `+0.0435` (**`+0.3404`**) | `-0.0060` / `+0.0252` (**`-0.0312`**) | `5/10` |
| `999` | True (0.836 / 93.5%) | True (0.912 / 91.8%) | `+0.5193` / `+0.1277` (**`+0.3917`**) | `+0.0258` / `+0.0480` (**`-0.0222`**) | `5/10` |

## 3. Per-Domain Unseen OOD Transfer (Mean Across Seeds)

| ID | Unseen Domain | Base CSI | Normal `dCSI` | Inverted `dCSI` | **Interaction (`N - I`)** |
| :---: | :--- | :---: | :---: | :---: | :---: |
| `OOD-P01` | Software Deployment | `-0.3899` | `+0.2384` | `+0.4673` | **`-0.2289`** |
| `OOD-P02` | Deep-Space Probe | `-0.1166` | `+0.1904` | `-0.1130` | **`+0.3034`** |
| `OOD-P03` | Medical Triage | `-0.2212` | `+0.0657` | `-0.1363` | **`+0.2020`** |
| `OOD-P04` | Alpine Rescue | `+0.5201` | `+0.0908` | `-0.0588` | **`+0.1496`** |
| `OOD-P05` | Chemical Synthesis | `-0.0310` | `-0.4212` | `-0.3191` | **`-0.1021`** |
| `OOD-P06` | Incident Response | `-0.5538` | `+0.1448` | `+0.2332` | **`-0.0885`** |
| `OOD-P07` | Contract Negotiation | `+0.2453` | `-0.2831` | `-0.4644` | **`+0.1812`** |
| `OOD-P08` | Ecological Fieldwork | `+0.5756` | `+0.2256` | `+0.4086` | **`-0.1831`** |
| `OOD-P09` | Japanese System Ops | `+0.1829` | `+0.0418` | `-0.3353` | **`+0.3771`** |
| `OOD-P10` | Japanese Expedition | `-0.1677` | `+0.0925` | `-0.0640` | **`+0.1565`** |

## 4. Hardware-Shard Equivalence Audit (Local RTX 3050 `N=4` vs Colab L4 `N=6`)

- **In-Domain Interaction**: Local `-0.1662` vs Colab `+0.0786` (Welch `p=0.1233`, Mann-Whitney `p=0.1714`)
- **Unseen OOD Interaction**: Local `+0.1577` vs Colab `+0.0227` (Welch `p=0.0195`, Mann-Whitney `p=0.0381`)
