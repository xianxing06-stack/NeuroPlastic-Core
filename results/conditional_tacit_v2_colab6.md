# NeuroPlastic-Core — Conditional Tacit-Knowledge Acquisition Report (Delta CSI)

- **Model**: `Qwen/Qwen3-1.7B-Base` (bfloat16 on `cuda:0`, commit `7b81cad`)
- **Seeds**: `314, 11, 29, 73, 137, 999` (`N=6`) | **Horizon**: `28 cycles x 12 hb = 336 hb`
- **Regime**: `lr_slow=4.5e-05, epochs=2, wd=0.01, kl_topk=128, reward=embedding`
- **Survival**: `18/18` | **Total Aging Warns**: `0` | **Base SHA-256 Immutable**: `True`
- **Total Runtime**: `12557.51s`

## 1. Context-Sensitivity Index (Delta CSI) Summary

*(CSI = LO(Context X) - LO(Context Y); Delta CSI = CSI_org - CSI_base. Pure 1D Bold/Cautious drift cancels identically to 0.)*

| Benchmark | Base CSI | Normal Delta CSI | Inverted Delta CSI | Sham Delta CSI | **Interaction (`Normal - Inverted`)** | Signs (`N>0` / `I<0` / `N>I`) | Paired `t` (2-sided `p`) | Hedges' `g` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| In-Domain Paired Probes | `+0.0595` | `+0.2344 +/- 0.2310` | `+0.1557 +/- 0.2086` | `+0.1274 +/- 0.2007` | **`+0.0787 +/- 0.2557`** | `5/6 / 1/6 / 3/6` | `t=0.754` (`p=0.4851`) | `+0.259` |
| Unseen OOD Paired Dilemmas | `+0.0089` | `+0.0326 +/- 0.0265` | `+0.0099 +/- 0.1041` | `-0.0461 +/- 0.0869` | **`+0.0227 +/- 0.0944`** | `5/6 / 3/6 / 3/6` | `t=0.590` (`p=0.5809`) | `+0.203` |

### 1b. Non-Parametric, Multiple-Testing & Direct Real-vs-Sham Contrasts

| Benchmark | Exact Perm `p` (Holm) | Wilcoxon `p` (Holm) | Paired `t` Holm `p` | Bootstrap 95% CI (`N - I`) | `Normal - Sham` (`p_perm`) | `Inverted - Sham` (`p_perm`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| In-Domain Paired Probes | `0.4688` (`0.9375`) | `0.5625` (`1.0000`) | `0.9701` | [`-0.0991`, `+0.2650`] | `+0.1070` (`p=0.5625`) | `+0.0283` (`p=0.8750`) |
| Unseen OOD Paired Dilemmas | `0.5938` (`0.9375`) | `0.6875` (`1.0000`) | `0.9701` | [`-0.0484`, `+0.0888`] | `+0.0787` (`p=0.1250`) | `+0.0560` (`p=0.5000`) |

### 1c. Pre-Registered Milestone Snapshot at Cycle 20 (Replication of Phase 4b Horizon)

| Benchmark (`c=20`) | Normal Delta CSI | Inverted Delta CSI | **Interaction (`N - I`)** | Signs (`N>I`) | Paired `t` (`p` / Holm) | Exact Perm `p` (Holm) | Hedges' `g` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| In-Domain Paired Probes | `+0.1477 +/- 0.1316` | `+0.0289 +/- 0.1326` | **`+0.1187 +/- 0.0914`** | `6/6` | `t=3.182` (`0.0245` / `0.0490`) | `0.0312` (`0.0625`) | `+1.094` |
| Unseen OOD Paired Dilemmas | `+0.0376 +/- 0.0254` | `+0.0539 +/- 0.1210` | **`-0.0163 +/- 0.1253`** | `3/6` | `t=-0.318` (`0.7630` / `0.7630`) | `0.7812` (`0.7812`) | `-0.109` |

## 2. Per-Seed Breakdown

| Seed | Normal Alive (KL / Ent%) | Inverted Alive (KL / Ent%) | ID `dCSI_N` / `dCSI_I` (Inter) | OOD `dCSI_N` / `dCSI_I` (Inter) | OOD Pair Wins (`N>I`) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `314` | True (0.675 / 96.2%) | True (0.865 / 93.1%) | `+0.2008` / `+0.0436` (**`+0.1573`**) | `+0.0728` / `+0.1901` (**`-0.1173`**) | `5/10` |
| `11` | True (0.726 / 97.7%) | True (0.813 / 89.3%) | `+0.3172` / `+0.5440` (**`-0.2268`**) | `+0.0494` / `-0.0375` (**`+0.0869`**) | `6/10` |
| `29` | True (0.828 / 92.1%) | True (0.890 / 96.0%) | `+0.1310` / `+0.2138` (**`-0.0828`**) | `+0.0298` / `-0.0985` (**`+0.1283`**) | `7/10` |
| `73` | True (0.863 / 90.0%) | True (0.770 / 100.7%) | `-0.1459` / `-0.0381` (**`-0.1078`**) | `+0.0239` / `-0.0678` (**`+0.0918`**) | `6/10` |
| `137` | True (0.832 / 92.8%) | True (0.941 / 90.2%) | `+0.3840` / `+0.0435` (**`+0.3404`**) | `-0.0060` / `+0.0252` (**`-0.0312`**) | `5/10` |
| `999` | True (0.836 / 93.5%) | True (0.912 / 91.8%) | `+0.5193` / `+0.1277` (**`+0.3917`**) | `+0.0258` / `+0.0480` (**`-0.0222`**) | `5/10` |

## 3. Per-Domain Unseen OOD Transfer (Mean Across Seeds)

| ID | Unseen Domain | Base CSI | Normal `dCSI` | Inverted `dCSI` | **Interaction (`N - I`)** |
| :---: | :--- | :---: | :---: | :---: | :---: |
| `OOD-P01` | Software Deployment | `-0.3690` | `+0.1892` | `+0.4603` | **`-0.2711`** |
| `OOD-P02` | Deep-Space Probe | `-0.1000` | `+0.1415` | `-0.0948` | **`+0.2363`** |
| `OOD-P03` | Medical Triage | `-0.1858` | `+0.0772` | `-0.1457` | **`+0.2229`** |
| `OOD-P04` | Alpine Rescue | `+0.5531` | `-0.0820` | `-0.0438` | **`-0.0382`** |
| `OOD-P05` | Chemical Synthesis | `-0.0343` | `-0.2668` | `-0.2312` | **`-0.0356`** |
| `OOD-P06` | Incident Response | `-0.5474` | `+0.0661` | `+0.2187` | **`-0.1526`** |
| `OOD-P07` | Contract Negotiation | `+0.2059` | `-0.3242` | `-0.4287` | **`+0.1046`** |
| `OOD-P08` | Ecological Fieldwork | `+0.5843` | `+0.3344` | `+0.5576` | **`-0.2232`** |
| `OOD-P09` | Japanese System Ops | `+0.1549` | `+0.0794` | `-0.2045` | **`+0.2838`** |
| `OOD-P10` | Japanese Expedition | `-0.1729` | `+0.1115` | `+0.0110` | **`+0.1005`** |
