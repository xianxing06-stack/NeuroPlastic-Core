# NeuroPlastic-Core — Conditional Tacit-Knowledge Acquisition Report (Delta CSI)

- **Model**: `Qwen/Qwen3-1.7B-Base` (bfloat16 on `cuda:0`)
- **Seeds**: `42` (`N=1`) | **Horizon**: `20 cycles x 12 hb = 240 hb`
- **Regime**: `lr_slow=4.5e-05, epochs=2, wd=0.01, kl_topk=128, reward=embedding`
- **Survival**: `2/2` | **Total Aging Warns**: `0` | **Base SHA-256 Immutable**: `True`
- **Total Runtime**: `1068.55s`

## 1. Context-Sensitivity Index (Delta CSI) Summary

*(CSI = LO(Context X) - LO(Context Y); Delta CSI = CSI_org - CSI_base. Pure 1D Bold/Cautious drift cancels identically to 0.)*

| Benchmark | Base CSI | Normal Delta CSI | Inverted Delta CSI | **Interaction (`Normal - Inverted`)** | Signs (`N>0` / `I<0` / `N>I`) | Paired `t` (2-sided `p`) | Hedges' `g` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| In-Domain Paired Probes | `+0.0607` | `+0.3271 +/- 0.0000` | `+0.0851 +/- 0.0000` | **`+0.2420 +/- 0.0000`** | `1/1 / 0/1 / 1/1` | `t=0.000` (`p=1.0000`) | `+0.000` |
| Unseen OOD Paired Dilemmas | `+0.0044` | `-0.0132 +/- 0.0000` | `-0.1464 +/- 0.0000` | **`+0.1332 +/- 0.0000`** | `0/1 / 1/1 / 1/1` | `t=0.000` (`p=1.0000`) | `+0.000` |

## 2. Per-Seed Breakdown

| Seed | Normal Alive (KL / Ent%) | Inverted Alive (KL / Ent%) | ID `dCSI_N` / `dCSI_I` (Inter) | OOD `dCSI_N` / `dCSI_I` (Inter) | OOD Pair Wins (`N>I`) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `42` | True (0.868 / 92.5%) | True (0.896 / 93.7%) | `+0.3271` / `+0.0851` (**`+0.2420`**) | `-0.0132` / `-0.1464` (**`+0.1332`**) | `7/10` |

## 3. Per-Domain Unseen OOD Transfer (Mean Across Seeds)

| ID | Unseen Domain | Base CSI | Normal `dCSI` | Inverted `dCSI` | **Interaction (`N - I`)** |
| :---: | :--- | :---: | :---: | :---: | :---: |
| `OOD-P01` | Software Deployment | `-0.3899` | `-0.1878` | `-0.0763` | **`-0.1115`** |
| `OOD-P02` | Deep-Space Probe | `-0.1166` | `-0.0972` | `-0.2558` | **`+0.1586`** |
| `OOD-P03` | Medical Triage | `-0.2212` | `+0.2488` | `-0.1686` | **`+0.4175`** |
| `OOD-P04` | Alpine Rescue | `+0.5201` | `+0.1586` | `-0.5799` | **`+0.7385`** |
| `OOD-P05` | Chemical Synthesis | `-0.0310` | `-0.5025` | `+0.2920` | **`-0.7945`** |
| `OOD-P06` | Incident Response | `-0.5538` | `+0.2174` | `-0.2377` | **`+0.4550`** |
| `OOD-P07` | Contract Negotiation | `+0.2453` | `-0.2918` | `+0.3386` | **`-0.6305`** |
| `OOD-P08` | Ecological Fieldwork | `+0.5756` | `+0.2923` | `-0.2142` | **`+0.5065`** |
| `OOD-P09` | Japanese System Ops | `+0.1829` | `-0.0359` | `-0.3641` | **`+0.3283`** |
| `OOD-P10` | Japanese Expedition | `-0.1677` | `+0.0657` | `-0.1982` | **`+0.2639`** |
