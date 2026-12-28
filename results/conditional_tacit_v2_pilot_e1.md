# NeuroPlastic-Core — Conditional Tacit-Knowledge Acquisition Report (Delta CSI)

- **Model**: `Qwen/Qwen3-1.7B-Base` (bfloat16 on `cuda:0`, commit `df4b201`)
- **Seeds**: `42, 100, 2026` (`N=3`) | **Horizon**: `24 cycles x 12 hb = 288 hb`
- **Regime**: `lr_slow=4.5e-05, epochs=2, wd=0.01, kl_topk=128, reward=embedding`
- **Survival**: `6/6` | **Total Aging Warns**: `0` | **Base SHA-256 Immutable**: `True`
- **Total Runtime**: `2976.75s`

## 1. Context-Sensitivity Index (Delta CSI) Summary

*(CSI = LO(Context X) - LO(Context Y); Delta CSI = CSI_org - CSI_base. Pure 1D Bold/Cautious drift cancels identically to 0.)*

| Benchmark | Base CSI | Normal Delta CSI | Inverted Delta CSI | **Interaction (`Normal - Inverted`)** | Signs (`N>0` / `I<0` / `N>I`) | Paired `t` (2-sided `p`) | Hedges' `g` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| In-Domain Paired Probes | `+0.0595` | `+0.3221 +/- 0.1851` | `-0.1440 +/- 0.1617` | **`+0.4661 +/- 0.1947`** | `3/3 / 3/3 / 3/3` | `t=4.147` (`p=0.0535`) | `+1.368` |
| Unseen OOD Paired Dilemmas | `+0.0089` | `+0.1642 +/- 0.0162` | `+0.0730 +/- 0.1512` | **`+0.0912 +/- 0.1630`** | `3/3 / 1/3 / 2/3` | `t=0.969` (`p=0.4348`) | `+0.320` |

### 1b. Non-Parametric, Multiple-Testing & Direct Real-vs-Sham Contrasts

| Benchmark | Exact Perm `p` (Holm) | Wilcoxon `p` (Holm) | Paired `t` Holm `p` | Bootstrap 95% CI (`N - I`) | `Normal - Sham` (`p_perm`) | `Inverted - Sham` (`p_perm`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| In-Domain Paired Probes | `0.2500` (`0.5000`) | `0.2500` (`0.5000`) | `0.1070` | [`+0.2416`, `+0.5874`] | — | — |
| Unseen OOD Paired Dilemmas | `0.5000` (`0.5000`) | `0.5000` (`0.5000`) | `0.4348` | [`-0.0872`, `+0.2323`] | — | — |

### 1c. Pre-Registered Milestone Snapshot at Cycle 20 (Replication of Phase 4b Horizon)

| Benchmark (`c=20`) | Normal Delta CSI | Inverted Delta CSI | **Interaction (`N - I`)** | Signs (`N>I`) | Paired `t` (`p` / Holm) | Exact Perm `p` (Holm) | Hedges' `g` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| In-Domain Paired Probes | `+0.1351 +/- 0.1233` | `-0.2248 +/- 0.0987` | **`+0.3599 +/- 0.1912`** | `3/3` | `t=3.261` (`0.0826` / `0.1651`) | `0.2500` (`0.5000`) | `+1.076` |
| Unseen OOD Paired Dilemmas | `+0.0931 +/- 0.1170` | `+0.0792 +/- 0.0589` | **`+0.0139 +/- 0.0991`** | `1/3` | `t=0.244` (`0.8303` / `0.8303`) | `1.0000` (`1.0000`) | `+0.080` |

## 2. Per-Seed Breakdown

| Seed | Normal Alive (KL / Ent%) | Inverted Alive (KL / Ent%) | ID `dCSI_N` / `dCSI_I` (Inter) | OOD `dCSI_N` / `dCSI_I` (Inter) | OOD Pair Wins (`N>I`) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `42` | True (0.969 / 95.5%) | True (0.940 / 93.3%) | `+0.1780` / `-0.0635` (**`+0.2416`**) | `+0.1549` / `+0.0264` (**`+0.1284`**) | `6/10` |
| `100` | True (0.897 / 93.0%) | True (0.829 / 95.6%) | `+0.5309` / `-0.0384` (**`+0.5693`**) | `+0.1830` / `-0.0494` (**`+0.2323`**) | `5/10` |
| `2026` | True (1.244 / 94.3%) | True (0.945 / 87.0%) | `+0.2573` / `-0.3301` (**`+0.5874`**) | `+0.1548` / `+0.2420` (**`-0.0872`**) | `5/10` |

## 3. Per-Domain Unseen OOD Transfer (Mean Across Seeds)

| ID | Unseen Domain | Base CSI | Normal `dCSI` | Inverted `dCSI` | **Interaction (`N - I`)** |
| :---: | :--- | :---: | :---: | :---: | :---: |
| `OOD-P01` | Software Deployment | `-0.3690` | `+0.5104` | `+0.2855` | **`+0.2249`** |
| `OOD-P02` | Deep-Space Probe | `-0.1000` | `+0.0093` | `-0.0784` | **`+0.0877`** |
| `OOD-P03` | Medical Triage | `-0.1858` | `+0.0031` | `-0.3281` | **`+0.3313`** |
| `OOD-P04` | Alpine Rescue | `+0.5531` | `+0.6264` | `+0.0863` | **`+0.5401`** |
| `OOD-P05` | Chemical Synthesis | `-0.0343` | `-0.6719` | `-0.5059` | **`-0.1659`** |
| `OOD-P06` | Incident Response | `-0.5474` | `+0.6551` | `+0.7823` | **`-0.1273`** |
| `OOD-P07` | Contract Negotiation | `+0.2059` | `-0.2903` | `+0.0030` | **`-0.2933`** |
| `OOD-P08` | Ecological Fieldwork | `+0.5843` | `+0.7133` | `+0.4433` | **`+0.2700`** |
| `OOD-P09` | Japanese System Ops | `+0.1549` | `-0.0398` | `-0.0327` | **`-0.0071`** |
| `OOD-P10` | Japanese Expedition | `-0.1729` | `+0.1264` | `+0.0749` | **`+0.0515`** |
