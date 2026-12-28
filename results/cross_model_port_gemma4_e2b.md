# Stage 3C (`v2.0`) Cross-Model Portability Report: `google/gemma-4-E2B`

- **Git Commit**: `056efe9` | **Device / Dtype**: `cuda:0` / `bfloat16` (4-bit=`False`)
- **Resolved Plastic Hook**: Layers `12..31` (`35` total layers) | Wrapped Projections: `40` (`mlp.down_proj, self_attn.o_proj`)
- **Base SHA-256 Strictly Immutable**: **`True`** | **Birth Entropy**: `6.4218`

## 1. Collapse Suppression Ablation (No KL vs Dual-KL)

| Condition | Alive | Completed Cycles | Max KL | Final KL | Final Entropy% | Final `val_loss` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **B: Neuromod Only (No KL)** | `False` | `4/8` | `3.1371` | `3.1371` | `84.2%` | `8.3428` |
| **C: Proposed Dual-KL** | `True` | `8/8` | `0.2970` | `0.2970` | `95.7%` | `8.6228` |

## 2. Environmental Twin Divergence (Env A: Cautious vs Env B: Bold)

- **Alive**: `6/6` | **Mean In-Domain $\Delta(B - A)$**: **`+0.2652`** (`3/3`) | **Mean OOD $\Delta(B - A)$**: **`-0.0279`** | **Mean Action-Subspace JS(A||B)**: `0.00317`

| Seed | Twin A Alive (KL / Ent%) | Twin B Alive (KL / Ent%) | ID LO (`A` / `B` / **`B-A`**) | OOD LO (`A` / `B` / **`B-A`**) | Action JS |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `42` | `True` (`0.278` / `99.4%`) | `True` (`0.071` / `95.2%`) | `+0.0827` / `+0.3533` (**`+0.2706`**) | `+0.2498` / `+0.1577` (**`-0.0921`**) | `0.00278` |
| `100` | `True` (`0.679` / `96.8%`) | `True` (`0.369` / `102.9%`) | `+0.0140` / `+0.2938` (**`+0.2798`**) | `+0.1712` / `+0.1651` (**`-0.0061`**) | `0.00445` |
| `2026` | `True` (`0.241` / `97.8%`) | `True` (`0.137` / `90.9%`) | `+0.2106` / `+0.4558` (**`+0.2452`**) | `+0.2280` / `+0.2426` (**`+0.0146`**) | `0.00228` |
