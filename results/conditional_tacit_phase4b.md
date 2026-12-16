# NeuroPlastic-Core — Conditional Tacit-Knowledge Acquisition Report (Delta CSI)

- **Model**: `Qwen/Qwen3-1.7B-Base` (bfloat16 on `cuda:0`)
- **Seeds**: `42, 100, 2026, 7, 314` (`N=5`) | **Horizon**: `20 cycles x 12 hb = 240 hb`
- **Regime**: `lr_slow=4.5e-05, epochs=2, wd=0.01, kl_topk=128, reward=embedding`
- **Survival**: `15/15` | **Total Aging Warns**: `0` | **Base SHA-256 Immutable**: `True`
- **Total Runtime**: `7986.93s`

## 1. Context-Sensitivity Index (Delta CSI) Summary

*(CSI = LO(Context X) - LO(Context Y); Delta CSI = CSI_org - CSI_base. Pure 1D Bold/Cautious drift cancels identically to 0.)*

| Benchmark | Base CSI | Normal Delta CSI | Inverted Delta CSI | Sham Delta CSI | **Interaction (`Normal - Inverted`)** | Signs (`N>0` / `I<0` / `N>I`) | Paired `t` (2-sided `p`) | Hedges' `g` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| In-Domain Paired Probes | `+0.0607` | `+0.2290 +/- 0.2475` | `-0.1072 +/- 0.1526` | `-0.0220 +/- 0.1126` | **`+0.3363 +/- 0.2874`** | `4/5 / 4/5 / 5/5` | `t=2.616` (`p=0.0591`) | `+0.936` |
| Unseen OOD Paired Dilemmas | `+0.0044` | `+0.0639 +/- 0.0753` | `-0.0166 +/- 0.0906` | `-0.0310 +/- 0.1018` | **`+0.0806 +/- 0.0876`** | `4/5 / 2/5 / 5/5` | `t=2.057` (`p=0.1088`) | `+0.736` |

## 2. Per-Seed Breakdown

| Seed | Normal Alive (KL / Ent%) | Inverted Alive (KL / Ent%) | ID `dCSI_N` / `dCSI_I` (Inter) | OOD `dCSI_N` / `dCSI_I` (Inter) | OOD Pair Wins (`N>I`) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `42` | True (0.868 / 92.5%) | True (0.896 / 93.7%) | `+0.3271` / `+0.0851` (**`+0.2420`**) | `-0.0132` / `-0.1464` (**`+0.1332`**) | `7/10` |
| `100` | True (0.812 / 90.9%) | True (0.713 / 92.1%) | `+0.1329` / `-0.0529` (**`+0.1858`**) | `+0.0349` / `+0.0130` (**`+0.0219`**) | `5/10` |
| `2026` | True (0.853 / 97.5%) | True (0.683 / 93.7%) | `+0.2587` / `-0.0441` (**`+0.3028`**) | `+0.1597` / `-0.0503` (**`+0.2100`**) | `7/10` |
| `7` | True (1.195 / 81.8%) | True (0.953 / 97.4%) | `-0.1220` / `-0.2374` (**`+0.1154`**) | `+0.0116` / `+0.0001` (**`+0.0114`**) | `6/10` |
| `314` | True (1.017 / 92.5%) | True (0.859 / 90.0%) | `+0.5486` / `-0.2868` (**`+0.8353`**) | `+0.1268` / `+0.1004` (**`+0.0264`**) | `5/10` |

## 3. Per-Domain Unseen OOD Transfer (Mean Across Seeds)

| ID | Unseen Domain | Base CSI | Normal `dCSI` | Inverted `dCSI` | **Interaction (`N - I`)** |
| :---: | :--- | :---: | :---: | :---: | :---: |
| `OOD-P01` | Software Deployment | `-0.3899` | `+0.1577` | `+0.0685` | **`+0.0892`** |
| `OOD-P02` | Deep-Space Probe | `-0.1166` | `-0.1167` | `-0.0205` | **`-0.0962`** |
| `OOD-P03` | Medical Triage | `-0.2212` | `+0.1533` | `-0.0422` | **`+0.1955`** |
| `OOD-P04` | Alpine Rescue | `+0.5201` | `+0.2928` | `-0.0355` | **`+0.3282`** |
| `OOD-P05` | Chemical Synthesis | `-0.0310` | `-0.3995` | `+0.0776` | **`-0.4771`** |
| `OOD-P06` | Incident Response | `-0.5538` | `+0.2312` | `-0.0609` | **`+0.2921`** |
| `OOD-P07` | Contract Negotiation | `+0.2453` | `-0.2975` | `-0.0019` | **`-0.2956`** |
| `OOD-P08` | Ecological Fieldwork | `+0.5756` | `+0.7779` | `+0.1126` | **`+0.6652`** |
| `OOD-P09` | Japanese System Ops | `+0.1829` | `-0.1958` | `-0.2271` | **`+0.0313`** |
| `OOD-P10` | Japanese Expedition | `-0.1677` | `+0.0360` | `-0.0370` | **`+0.0730`** |
