# NeuroPlastic-Core — Conditional Tacit-Knowledge Acquisition Report (Delta CSI)

- **Model**: `Qwen/Qwen3-1.7B-Base` (bfloat16 on `cuda:0`, commit `7b81cad`)
- **Seeds**: `42, 100, 2026, 7` (`N=4`) | **Horizon**: `28 cycles x 12 hb = 336 hb`
- **Regime**: `lr_slow=4.5e-05, epochs=2, wd=0.01, kl_topk=128, reward=embedding`
- **Survival**: `12/12` | **Total Aging Warns**: `0` | **Base SHA-256 Immutable**: `True`
- **Total Runtime**: `11393.77s`

## 1. Context-Sensitivity Index (Delta CSI) Summary

*(CSI = LO(Context X) - LO(Context Y); Delta CSI = CSI_org - CSI_base. Pure 1D Bold/Cautious drift cancels identically to 0.)*

| Benchmark | Base CSI | Normal Delta CSI | Inverted Delta CSI | Sham Delta CSI | **Interaction (`Normal - Inverted`)** | Signs (`N>0` / `I<0` / `N>I`) | Paired `t` (2-sided `p`) | Hedges' `g` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| In-Domain Paired Probes | `+0.0607` | `-0.0188 +/- 0.1659` | `+0.1474 +/- 0.0927` | `+0.0805 +/- 0.1700` | **`-0.1662 +/- 0.1915`** | `1/4 / 0/4 / 1/4` | `t=-1.735` (`p=0.1811`) | `-0.631` |
| Unseen OOD Paired Dilemmas | `+0.0044` | `+0.0474 +/- 0.0727` | `-0.1103 +/- 0.0753` | `-0.0710 +/- 0.1242` | **`+0.1577 +/- 0.0506`** | `2/4 / 4/4 / 4/4` | `t=6.239` (`p=0.0083`) | `+2.269` |

### 1b. Non-Parametric, Multiple-Testing & Direct Real-vs-Sham Contrasts

| Benchmark | Exact Perm `p` (Holm) | Wilcoxon `p` (Holm) | Paired `t` Holm `p` | Bootstrap 95% CI (`N - I`) | `Normal - Sham` (`p_perm`) | `Inverted - Sham` (`p_perm`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| In-Domain Paired Probes | `0.2500` (`0.2500`) | `0.2500` (`0.2500`) | `0.1811` | [`-0.3390`, `+0.0122`] | `-0.0993` (`p=0.3750`) | `+0.0669` (`p=0.5000`) |
| Unseen OOD Paired Dilemmas | `0.1250` (`0.2500`) | `0.1250` (`0.2500`) | `0.0166` | [`+0.1086`, `+0.1971`] | `+0.1184` (`p=0.2500`) | `-0.0393` (`p=0.3750`) |

### 1c. Pre-Registered Milestone Snapshot at Cycle 20 (Replication of Phase 4b Horizon)

| Benchmark (`c=20`) | Normal Delta CSI | Inverted Delta CSI | **Interaction (`N - I`)** | Signs (`N>I`) | Paired `t` (`p` / Holm) | Exact Perm `p` (Holm) | Hedges' `g` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| In-Domain Paired Probes | `+0.0765 +/- 0.1950` | `+0.0303 +/- 0.1187` | **`+0.0462 +/- 0.2027`** | `2/4` | `t=0.455` (`0.6798` / `0.6798`) | `0.7500` (`0.7500`) | `+0.166` |
| Unseen OOD Paired Dilemmas | `+0.0324 +/- 0.0792` | `-0.0083 +/- 0.0662` | **`+0.0407 +/- 0.0359`** | `3/4` | `t=2.263` (`0.1086` / `0.2173`) | `0.2500` (`0.5000`) | `+0.823` |

## 2. Per-Seed Breakdown

| Seed | Normal Alive (KL / Ent%) | Inverted Alive (KL / Ent%) | ID `dCSI_N` / `dCSI_I` (Inter) | OOD `dCSI_N` / `dCSI_I` (Inter) | OOD Pair Wins (`N>I`) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `42` | True (0.484 / 93.3%) | True (0.875 / 98.5%) | `-0.1220` / `+0.2730` (**`-0.3950`**) | `+0.0567` / `-0.0310` (**`+0.0877`**) | `8/10` |
| `100` | True (0.689 / 81.2%) | True (0.750 / 88.9%) | `-0.0634` / `+0.1077` (**`-0.1711`**) | `-0.0029` / `-0.1666` (**`+0.1637`**) | `8/10` |
| `2026` | True (0.715 / 91.5%) | True (0.699 / 90.6%) | `+0.2269` / `+0.1531` (**`+0.0738`**) | `+0.1467` / `-0.0614` (**`+0.2082`**) | `8/10` |
| `7` | True (0.861 / 93.6%) | True (0.811 / 89.0%) | `-0.1165` / `+0.0558` (**`-0.1724`**) | `-0.0109` / `-0.1821` (**`+0.1712`**) | `6/10` |

## 3. Per-Domain Unseen OOD Transfer (Mean Across Seeds)

| ID | Unseen Domain | Base CSI | Normal `dCSI` | Inverted `dCSI` | **Interaction (`N - I`)** |
| :---: | :--- | :---: | :---: | :---: | :---: |
| `OOD-P01` | Software Deployment | `-0.3899` | `+0.3121` | `+0.4778` | **`-0.1657`** |
| `OOD-P02` | Deep-Space Probe | `-0.1166` | `+0.2637` | `-0.1403` | **`+0.4040`** |
| `OOD-P03` | Medical Triage | `-0.2212` | `+0.0484` | `-0.1222` | **`+0.1706`** |
| `OOD-P04` | Alpine Rescue | `+0.5201` | `+0.3500` | `-0.0812` | **`+0.4312`** |
| `OOD-P05` | Chemical Synthesis | `-0.0310` | `-0.6527` | `-0.4509` | **`-0.2018`** |
| `OOD-P06` | Incident Response | `-0.5538` | `+0.2627` | `+0.2550` | **`+0.0077`** |
| `OOD-P07` | Contract Negotiation | `+0.2453` | `-0.2216` | `-0.5178` | **`+0.2962`** |
| `OOD-P08` | Ecological Fieldwork | `+0.5756` | `+0.0623` | `+0.1851` | **`-0.1228`** |
| `OOD-P09` | Japanese System Ops | `+0.1829` | `-0.0145` | `-0.5315` | **`+0.5171`** |
| `OOD-P10` | Japanese Expedition | `-0.1677` | `+0.0639` | `-0.1766` | **`+0.2405`** |
